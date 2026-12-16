use crate::cost::Cost;
use crate::error::{Error, Result};
use crate::fault::{Fault, active};
use crate::ledger::DiscardPermit;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par, c64};

const NEGLIGIBLE: f64 = 1e-15;
const NORM_TOLERANCE: f64 = 1e-10;

pub type Matrix = Mat<c64>;
pub type SiteGate = [[c64; 2]; 2];
pub type PairGate = [[c64; 4]; 4];

pub const ZERO: c64 = c64::new(0.0, 0.0);
pub const ONE: c64 = c64::new(1.0, 0.0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sweep {
    Left,
    Right,
}

#[derive(Clone, Debug)]
pub struct SiteTensor {
    pub left: usize,
    pub right: usize,
    pub entries: Vec<c64>,
}

#[derive(Clone, Debug)]
pub struct Mps {
    sites: Vec<[Matrix; 2]>,
    qubit_at: Vec<usize>,
    site_of: Vec<usize>,
    center: usize,
}

pub fn multiply(lhs: MatRef<'_, c64>, rhs: MatRef<'_, c64>) -> Matrix {
    let mut product = Mat::zeros(lhs.nrows(), rhs.ncols());
    matmul(&mut product, Accum::Replace, lhs, rhs, ONE, Par::Seq);
    product
}

pub fn accumulate_adjoint(target: &mut Matrix, lhs: MatRef<'_, c64>, rhs: MatRef<'_, c64>) {
    matmul(target, Accum::Add, lhs.adjoint(), rhs, ONE, Par::Seq);
}

fn combine(blocks: [&Matrix; 2], weights: [c64; 2]) -> Matrix {
    Mat::from_fn(blocks[0].nrows(), blocks[0].ncols(), |r, c| {
        weights[0] * blocks[0][(r, c)] + weights[1] * blocks[1][(r, c)]
    })
}

fn stack_rows(blocks: &[Matrix; 2]) -> Matrix {
    let rows = blocks[0].nrows();
    Mat::from_fn(2 * rows, blocks[0].ncols(), |r, c| {
        blocks[r / rows][(r % rows, c)]
    })
}

fn stack_columns_adjoint(blocks: &[Matrix; 2]) -> Matrix {
    let columns = blocks[0].ncols();
    Mat::from_fn(2 * columns, blocks[0].nrows(), |r, c| {
        blocks[r / columns][(c, r % columns)].conj()
    })
}

impl Mps {
    pub fn zero_state(qubits: usize) -> Self {
        let site = || {
            [
                Mat::from_fn(1, 1, |_, _| ONE),
                Mat::from_fn(1, 1, |_, _| ZERO),
            ]
        };
        Self {
            sites: (0..qubits).map(|_| site()).collect(),
            qubit_at: (0..qubits).collect(),
            site_of: (0..qubits).collect(),
            center: 0,
        }
    }

    pub fn from_tensors(tensors: &[SiteTensor]) -> Result<Self> {
        if !(1..=64).contains(&tensors.len()) {
            return Err(Error::QubitCount(tensors.len()));
        }
        let mut bond = 1;
        let mut sites = Vec::with_capacity(tensors.len());
        for tensor in tensors {
            if tensor.left != bond || tensor.entries.len() != 2 * tensor.left * tensor.right {
                return Err(Error::InitialState("bond dimensions do not match"));
            }
            if !tensor
                .entries
                .iter()
                .all(|v| v.re.is_finite() && v.im.is_finite())
            {
                return Err(Error::NotFinite("initial state"));
            }
            let block = |s: usize| {
                Mat::from_fn(tensor.left, tensor.right, |l, r| {
                    tensor.entries[(2 * l + s) * tensor.right + r]
                })
            };
            sites.push([block(0), block(1)]);
            bond = tensor.right;
        }
        if bond != 1 {
            return Err(Error::InitialState("the last bond must have dimension 1"));
        }
        let qubits = tensors.len();
        let mut state = Self {
            sites,
            qubit_at: (0..qubits).collect(),
            site_of: (0..qubits).collect(),
            center: qubits - 1,
        };
        state.move_center(0, &mut Cost::default());
        let norm = state.norm();
        if (norm - 1.0).abs() > NORM_TOLERANCE {
            return Err(Error::InitialState("the state must have norm 1"));
        }
        for block in &mut state.sites[0] {
            *block = Mat::from_fn(block.nrows(), block.ncols(), |r, c| block[(r, c)] / norm);
        }
        Ok(state)
    }

    pub fn qubits(&self) -> usize {
        self.sites.len()
    }

    pub fn site_of(&self, qubit: usize) -> usize {
        self.site_of[qubit]
    }

    pub fn qubit_at(&self, site: usize) -> usize {
        self.qubit_at[site]
    }

    pub fn center(&self) -> usize {
        self.center
    }

    pub fn tensor(&self, site: usize) -> &[Matrix; 2] {
        &self.sites[site]
    }

    pub fn bond_after(&self, site: usize) -> usize {
        self.sites[site][0].ncols()
    }

    pub fn max_bond(&self) -> usize {
        (0..self.qubits())
            .map(|s| self.bond_after(s))
            .max()
            .unwrap_or(1)
    }

    pub fn norm(&self) -> f64 {
        let [a, b] = &self.sites[self.center];
        (a.squared_norm_l2() + b.squared_norm_l2()).sqrt()
    }

    pub fn apply_site_gate(&mut self, qubit: usize, gate: &SiteGate) {
        let site = self.site_of[qubit];
        let [a, b] = &self.sites[site];
        self.sites[site] = [combine([a, b], gate[0]), combine([a, b], gate[1])];
    }

    pub fn move_center(&mut self, target: usize, cost: &mut Cost) {
        if active(Fault::MisplaceOrthogonalityCenter) {
            self.center = target;
            return;
        }
        while self.center < target {
            self.shift_right(cost);
        }
        while self.center > target {
            self.shift_left(cost);
        }
    }

    fn shift_right(&mut self, cost: &mut Cost) {
        let site = self.center;
        let stacked = stack_rows(&self.sites[site]);
        cost.record_product(stacked.nrows(), stacked.ncols(), stacked.ncols());
        let factors = stacked.qr();
        let (q, r) = (factors.compute_thin_Q(), factors.thin_R());
        let rows = self.sites[site][0].nrows();
        self.sites[site] = [0, 1].map(|s| q.subrows(s * rows, rows).to_owned());
        let next = &self.sites[site + 1];
        self.sites[site + 1] = [multiply(r, next[0].as_ref()), multiply(r, next[1].as_ref())];
        self.center += 1;
    }

    fn shift_left(&mut self, cost: &mut Cost) {
        let site = self.center;
        let stacked = stack_columns_adjoint(&self.sites[site]);
        cost.record_product(stacked.nrows(), stacked.ncols(), stacked.ncols());
        let factors = stacked.qr();
        let q = factors.compute_thin_Q();
        let r = factors.thin_R().adjoint().to_owned();
        let columns = self.sites[site][0].ncols();
        self.sites[site] = [0, 1].map(|s| q.subrows(s * columns, columns).adjoint().to_owned());
        let previous = &self.sites[site - 1];
        self.sites[site - 1] = [
            multiply(previous[0].as_ref(), r.as_ref()),
            multiply(previous[1].as_ref(), r.as_ref()),
        ];
        self.center -= 1;
    }

    pub fn exchange_labels(&mut self, site: usize) {
        self.qubit_at.swap(site, site + 1);
        self.site_of[self.qubit_at[site]] = site;
        self.site_of[self.qubit_at[site + 1]] = site + 1;
    }

    pub fn apply_pair_gate(&mut self, site: usize, gate: &PairGate) -> PairBlock {
        let [left, right] = [&self.sites[site], &self.sites[site + 1]];
        let products: Vec<Matrix> = (0..4)
            .map(|s| multiply(left[s / 2].as_ref(), right[s % 2].as_ref()))
            .collect();
        let (rows, columns) = (products[0].nrows(), products[0].ncols());
        let mut block: Matrix = Mat::zeros(2 * rows, 2 * columns);
        for (target, weights) in gate.iter().enumerate() {
            for (source, &weight) in weights.iter().enumerate() {
                if weight == ZERO {
                    continue;
                }
                let (top, side) = ((target / 2) * rows, (target % 2) * columns);
                for c in 0..columns {
                    for r in 0..rows {
                        block[(top + r, side + c)] += weight * products[source][(r, c)];
                    }
                }
            }
        }
        PairBlock { site, block }
    }

    pub(crate) fn split_pair(
        &mut self,
        _permit: &DiscardPermit,
        pair: &PairBlock,
        max_bond: usize,
        sweep: Sweep,
        cost: &mut Cost,
    ) -> Result<f64> {
        let block = &pair.block;
        cost.record_decomposition(block.nrows(), block.ncols());
        let factors = block.thin_svd().map_err(|_| Error::Decomposition)?;
        let values: Vec<f64> = factors.S().column_vector().iter().map(|v| v.re).collect();
        let cutoff = NEGLIGIBLE * values[0];
        let significant = values.iter().take_while(|&&v| v > cutoff).count();
        let kept = significant.clamp(1, max_bond.max(1));
        let lost = values[kept..].iter().map(|v| v * v).sum::<f64>().sqrt();

        let mut scale = 1.0;
        if active(Fault::RenormalizeAfterTruncation) {
            scale = 1.0 / values[..kept].iter().map(|v| v * v).sum::<f64>().sqrt();
        }
        let weight = |k: usize, carries: bool| if carries { values[k] * scale } else { 1.0 };
        let (rows, columns) = (block.nrows() / 2, block.ncols() / 2);
        let (u, v) = (factors.U(), factors.V());
        let left_carries = sweep == Sweep::Left;
        self.sites[pair.site] = [0, 1].map(|s| {
            Mat::from_fn(rows, kept, |r, k| {
                u[(s * rows + r, k)] * weight(k, left_carries)
            })
        });
        self.sites[pair.site + 1] = [0, 1].map(|s| {
            Mat::from_fn(kept, columns, |k, c| {
                v[(s * columns + c, k)].conj() * weight(k, !left_carries)
            })
        });
        self.center = match sweep {
            Sweep::Left => pair.site,
            Sweep::Right => pair.site + 1,
        };
        Ok(lost)
    }

    pub fn amplitudes(&self) -> Vec<c64> {
        let qubits = self.qubits();
        (0..1usize << qubits)
            .map(|index| {
                let mut row: Matrix = Mat::from_fn(1, 1, |_, _| ONE);
                for site in 0..qubits {
                    let bit = (index >> self.qubit_at[site]) & 1;
                    row = multiply(row.as_ref(), self.sites[site][bit].as_ref());
                }
                row[(0, 0)]
            })
            .collect()
    }
}

pub struct PairBlock {
    site: usize,
    block: Matrix,
}
