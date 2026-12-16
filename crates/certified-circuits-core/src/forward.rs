use crate::circuit::{Circuit, Op};
use crate::cost::{Cost, Meter};
use crate::error::{Error, Result};
use crate::ledger::StateLedger;
use crate::mps::{Mps, ONE, PairGate, SiteGate, Sweep, ZERO};
use crate::pauli::{PauliWord, Symbol};
use faer::c64;

pub const IDENTITY_GATE: SiteGate = [[ONE, ZERO], [ZERO, ONE]];
const IDENTITY_PAIR: PairGate = permutation([0, 1, 2, 3]);
const SWAP: PairGate = permutation([0, 2, 1, 3]);

const fn permutation(images: [usize; 4]) -> PairGate {
    let mut gate = [[ZERO; 4]; 4];
    let mut column = 0;
    while column < 4 {
        gate[images[column]][column] = ONE;
        column += 1;
    }
    gate
}

pub fn symbol_matrix(symbol: Symbol) -> SiteGate {
    let imaginary = c64::new(0.0, 1.0);
    match symbol {
        Symbol::I => IDENTITY_GATE,
        Symbol::X => [[ZERO, ONE], [ONE, ZERO]],
        Symbol::Y => [[ZERO, -imaginary], [imaginary, ZERO]],
        Symbol::Z => [[ONE, ZERO], [ZERO, -ONE]],
    }
}

pub fn site_product(a: &SiteGate, b: &SiteGate) -> SiteGate {
    let entry = |r: usize, c: usize| a[r][0] * b[0][c] + a[r][1] * b[1][c];
    [[entry(0, 0), entry(0, 1)], [entry(1, 0), entry(1, 1)]]
}

pub fn site_adjoint(a: &SiteGate) -> SiteGate {
    [
        [a[0][0].conj(), a[1][0].conj()],
        [a[0][1].conj(), a[1][1].conj()],
    ]
}

fn single_qubit_gate(op: Op) -> Option<(usize, SiteGate)> {
    match op {
        Op::Rotation { axis, angle } if axis.weight() == 1 => {
            let qubit = axis.support().trailing_zeros() as usize;
            let (sine, cosine) = (angle / 2.0).sin_cos();
            let pauli = symbol_matrix(axis.symbol(qubit));
            let entry = |r: usize, c: usize| {
                IDENTITY_GATE[r][c] * cosine - c64::new(0.0, 1.0) * pauli[r][c] * sine
            };
            Some((
                qubit,
                [[entry(0, 0), entry(0, 1)], [entry(1, 0), entry(1, 1)]],
            ))
        }
        Op::H { qubit } => {
            let h = c64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0);
            Some((qubit, [[h, h], [h, -h]]))
        }
        _ => None,
    }
}

fn pair_gate(op: Op, first: usize, second: usize) -> PairGate {
    match op {
        Op::Cz { .. } => {
            let mut gate = IDENTITY_PAIR;
            gate[3][3] = -ONE;
            gate
        }
        Op::Cx { control, .. } if control == first => permutation([0, 1, 3, 2]),
        Op::Cx { .. } => permutation([0, 3, 2, 1]),
        Op::Rotation { axis, angle } => {
            let (sine, cosine) = (angle / 2.0).sin_cos();
            let (p, q) = (
                symbol_matrix(axis.symbol(first)),
                symbol_matrix(axis.symbol(second)),
            );
            let mut gate = [[ZERO; 4]; 4];
            for (row, entries) in gate.iter_mut().enumerate() {
                for (column, entry) in entries.iter_mut().enumerate() {
                    let pauli = p[row / 2][column / 2] * q[row % 2][column % 2];
                    let diagonal = if row == column { cosine } else { 0.0 };
                    *entry = c64::new(diagonal, 0.0) - c64::new(0.0, sine) * pauli;
                }
            }
            gate
        }
        Op::H { .. } => IDENTITY_PAIR,
    }
}

fn endpoints(op: Op) -> (usize, usize) {
    let support = op.support();
    (
        support.trailing_zeros() as usize,
        63 - support.leading_zeros() as usize,
    )
}

#[derive(Clone, Debug)]
pub struct Evolution {
    state: Mps,
    ledger: StateLedger,
    working_bond: usize,
}

impl Evolution {
    fn new(checkpoint: &Checkpoint, max_bond: usize) -> Self {
        Self {
            state: checkpoint.state.clone(),
            ledger: StateLedger::starting_from(checkpoint.error),
            working_bond: 2 * max_bond,
        }
    }

    fn apply(&mut self, op: Op, cost: &mut Cost) -> Result<()> {
        if let Some((qubit, gate)) = single_qubit_gate(op) {
            self.state.apply_site_gate(qubit, &gate);
            return Ok(());
        }
        let (a, b) = endpoints(op);
        let (mut low, mut high) = {
            let sites = (self.state.site_of(a), self.state.site_of(b));
            (sites.0.min(sites.1), sites.0.max(sites.1))
        };
        let center = self.state.center();
        let from_left = center.abs_diff(low) <= center.abs_diff(high);
        while high - low > 1 {
            if from_left {
                self.apply_pair(low, &SWAP, Sweep::Right, cost)?;
                self.state.exchange_labels(low);
                low += 1;
            } else {
                self.apply_pair(high - 1, &SWAP, Sweep::Left, cost)?;
                self.state.exchange_labels(high - 1);
                high -= 1;
            }
        }
        let gate = pair_gate(op, self.state.qubit_at(low), self.state.qubit_at(high));
        let sweep = if from_left { Sweep::Right } else { Sweep::Left };
        self.apply_pair(low, &gate, sweep, cost)
    }

    fn apply_pair(
        &mut self,
        site: usize,
        gate: &PairGate,
        sweep: Sweep,
        cost: &mut Cost,
    ) -> Result<()> {
        let center = self.state.center();
        self.state
            .move_center(if center <= site { site } else { site + 1 }, cost);
        let pair = self.state.apply_pair_gate(site, gate);
        let _ = self
            .ledger
            .split(&mut self.state, &pair, self.working_bond, sweep, cost)?;
        Ok(())
    }

    fn compress(&mut self, max_bond: usize, cost: &mut Cost) -> Result<()> {
        if self.state.max_bond() > max_bond {
            let last = self.state.qubits() - 1;
            self.state.move_center(last, cost);
            for site in (0..last).rev() {
                let pair = self.state.apply_pair_gate(site, &IDENTITY_PAIR);
                let _ = self
                    .ledger
                    .split(&mut self.state, &pair, max_bond, Sweep::Left, cost)?;
            }
        }
        self.state.move_center(0, cost);
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub state: Mps,
    pub error: f64,
}

#[derive(Clone, Debug)]
pub struct StatePass {
    checkpoints: Vec<Checkpoint>,
    max_bond: usize,
}

impl StatePass {
    pub fn run(
        circuit: &Circuit,
        initial: &Mps,
        max_bond: usize,
        meter: &mut Meter,
    ) -> Result<Option<Self>> {
        if initial.qubits() != circuit.qubits() {
            return Err(Error::InitialState("it has the wrong number of qubits"));
        }
        let mut checkpoints = vec![Checkpoint {
            state: initial.clone(),
            error: 0.0,
        }];
        for layer in circuit.layers() {
            let previous = &checkpoints[checkpoints.len() - 1];
            let mut evolution = Evolution::new(previous, max_bond);
            for &op in layer {
                evolution.apply(op, &mut meter.cost)?;
                if meter.exhausted() {
                    return Ok(None);
                }
            }
            evolution.compress(max_bond, &mut meter.cost)?;
            checkpoints.push(Checkpoint {
                error: evolution.ledger.total(),
                state: evolution.state,
            });
        }
        Ok(Some(Self {
            checkpoints,
            max_bond,
        }))
    }

    pub fn checkpoint(&self, layer: usize) -> &Checkpoint {
        &self.checkpoints[layer]
    }

    pub fn last(&self) -> &Checkpoint {
        &self.checkpoints[self.checkpoints.len() - 1]
    }

    pub fn replay<'a>(&'a self, circuit: &'a Circuit, layer: usize) -> LayerReplay<'a> {
        LayerReplay {
            ops: &circuit.layers()[layer],
            evolution: Evolution::new(&self.checkpoints[layer], self.max_bond),
            applied: 0,
            entangled: false,
            canonical: self.checkpoints[layer].state.clone(),
        }
    }
}

pub struct LayerReplay<'a> {
    ops: &'a [Op],
    evolution: Evolution,
    applied: usize,
    entangled: bool,
    canonical: Mps,
}

pub struct Frame<'a> {
    pub state: &'a Mps,
    pub locals: Vec<SiteGate>,
    pub error: f64,
}

impl LayerReplay<'_> {
    fn advance(&mut self, offset: usize, cost: &mut Cost) -> Result<()> {
        let entangling_end = self.ops[..offset]
            .iter()
            .rposition(|op| op.is_entangling())
            .map_or(0, |position| position + 1);
        while self.applied < entangling_end {
            self.evolution.apply(self.ops[self.applied], cost)?;
            self.applied += 1;
            self.entangled = true;
        }
        Ok(())
    }

    pub fn error_at(&mut self, offset: usize, cost: &mut Cost) -> Result<f64> {
        self.advance(offset, cost)?;
        Ok(self.evolution.ledger.total())
    }

    pub fn frame(&mut self, offset: usize, cost: &mut Cost) -> Result<Frame<'_>> {
        self.advance(offset, cost)?;
        if self.entangled {
            self.canonical = self.evolution.state.clone();
            self.canonical.move_center(0, cost);
            self.entangled = false;
        }
        let mut locals = vec![IDENTITY_GATE; self.canonical.qubits()];
        for &op in &self.ops[self.applied..offset] {
            if let Some((qubit, gate)) = single_qubit_gate(op) {
                locals[qubit] = site_product(&gate, &locals[qubit]);
            }
        }
        Ok(Frame {
            state: &self.canonical,
            locals,
            error: self.evolution.ledger.total(),
        })
    }
}

pub fn conjugated_symbols(local: &SiteGate) -> [SiteGate; 4] {
    let adjoint = site_adjoint(local);
    [Symbol::I, Symbol::X, Symbol::Y, Symbol::Z].map(|symbol| {
        if symbol == Symbol::I {
            IDENTITY_GATE
        } else {
            site_product(&adjoint, &site_product(&symbol_matrix(symbol), local))
        }
    })
}

pub fn untouched(qubits: usize) -> Vec<SiteGate> {
    vec![IDENTITY_GATE; qubits]
}

pub fn word_symbol(word: PauliWord, qubit: usize) -> usize {
    word.symbol(qubit) as usize
}
