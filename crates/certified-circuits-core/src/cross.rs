use crate::cost::Meter;
use crate::error::{Result, finite};
use crate::forward::{conjugated_symbols, word_symbol};
use crate::mps::{Matrix, Mps, ONE, SiteGate, ZERO, accumulate_adjoint, multiply};
use crate::pauli::PauliWord;
use faer::{Mat, unzip, zip};

struct OrderedTerm {
    key: u128,
    depth: usize,
    coefficient: f64,
}

impl OrderedTerm {
    fn symbol(&self, site: usize) -> usize {
        (self.key >> (126 - 2 * site)) as usize & 3
    }
}

fn site_key(state: &Mps, word: PauliWord) -> (u128, usize) {
    let mut key = 0u128;
    let mut depth = 0;
    let mut support = word.support();
    while support != 0 {
        let qubit = support.trailing_zeros() as usize;
        support &= support - 1;
        let site = state.site_of(qubit);
        key |= (word_symbol(word, qubit) as u128) << (126 - 2 * site);
        depth = depth.max(site + 1);
    }
    (key, depth)
}

fn order_terms(state: &Mps, terms: &[(PauliWord, f64)]) -> Vec<OrderedTerm> {
    let mut ordered: Vec<OrderedTerm> = terms
        .iter()
        .map(|&(word, coefficient)| {
            let (key, depth) = site_key(state, word);
            OrderedTerm {
                key,
                depth,
                coefficient,
            }
        })
        .collect();
    ordered.sort_unstable_by_key(|term| term.key);
    ordered
}

fn shared_sites(previous: u128, current: u128) -> usize {
    (previous ^ current).leading_zeros() as usize / 2
}

pub fn count_nodes(state: &Mps, terms: &[(PauliWord, f64)]) -> u64 {
    let (mut previous, mut stacked, mut nodes) = (0u128, 0usize, 0u64);
    for term in order_terms(state, terms) {
        let reusable = shared_sites(previous, term.key).min(stacked);
        nodes += term.depth.saturating_sub(reusable) as u64;
        stacked = reusable.max(term.depth.saturating_sub(1));
        previous = term.key;
    }
    nodes
}

struct Environment {
    matrix: Matrix,
    extended: Option<[Matrix; 2]>,
}

pub fn expectation(
    state: &Mps,
    locals: &[SiteGate],
    terms: &[(PauliWord, f64)],
    meter: &mut Meter,
) -> Result<Option<f64>> {
    let symbols: Vec<[SiteGate; 4]> = (0..state.qubits())
        .map(|site| conjugated_symbols(&locals[state.qubit_at(site)]))
        .collect();
    let mut stack = vec![Environment {
        matrix: Mat::from_fn(1, 1, |_, _| ONE),
        extended: None,
    }];
    let mut previous = 0u128;
    let mut total = 0.0;
    for term in order_terms(state, terms) {
        let reusable = shared_sites(previous, term.key).min(stack.len() - 1);
        stack.truncate(reusable + 1);
        for site in stack.len() - 1..term.depth.saturating_sub(1) {
            let operator = &symbols[site][term.symbol(site)];
            let next = extend(&mut stack[site], state, site, operator, meter);
            stack.push(Environment {
                matrix: next,
                extended: None,
            });
        }
        previous = term.key;
        let value = if stack.len() > term.depth {
            trace(&stack[term.depth].matrix)
        } else {
            let site = term.depth - 1;
            let operator = &symbols[site][term.symbol(site)];
            close(&mut stack[site], state, site, operator, meter)
        };
        total += term.coefficient * value;
        if meter.exhausted() {
            return Ok(None);
        }
    }
    finite(total, "expectation value").map(Some)
}

fn trace(matrix: &Matrix) -> f64 {
    (0..matrix.nrows()).map(|i| matrix[(i, i)].re).sum()
}

fn apply_tensor<'a>(
    environment: &'a mut Environment,
    state: &Mps,
    site: usize,
    meter: &mut Meter,
) -> &'a [Matrix; 2] {
    let Environment { matrix, extended } = environment;
    extended.get_or_insert_with(|| {
        let tensor = state.tensor(site);
        let (rows, columns) = (tensor[0].nrows(), tensor[0].ncols());
        meter.cost.record_product(rows, rows, 2 * columns);
        [0, 1].map(|s| multiply(matrix.as_ref(), tensor[s].as_ref()))
    })
}

fn close(
    environment: &mut Environment,
    state: &Mps,
    site: usize,
    operator: &SiteGate,
    meter: &mut Meter,
) -> f64 {
    meter.cost.tree_nodes += 1;
    let tensor = state.tensor(site);
    let extended = apply_tensor(environment, state, site, meter);
    meter
        .cost
        .record_product(2, tensor[0].nrows(), tensor[0].ncols());
    let mut total = 0.0;
    for bra in 0..2 {
        for ket in 0..2 {
            let weight = operator[bra][ket];
            if weight != ZERO {
                let mut overlap = ZERO;
                zip!(&tensor[bra], &extended[ket])
                    .for_each(|unzip!(a, b)| overlap += a.conj() * *b);
                total += (weight * overlap).re;
            }
        }
    }
    total
}

fn extend(
    environment: &mut Environment,
    state: &Mps,
    site: usize,
    operator: &SiteGate,
    meter: &mut Meter,
) -> Matrix {
    let tensor = state.tensor(site);
    let (rows, columns) = (tensor[0].nrows(), tensor[0].ncols());
    meter.cost.tree_nodes += 1;
    let extended = apply_tensor(environment, state, site, meter);
    meter.cost.record_product(2 * columns, rows, columns);
    let mut result = Mat::zeros(columns, columns);
    for bra in 0..2 {
        let mut mixed: Matrix = Mat::zeros(rows, columns);
        for (ket, source) in extended.iter().enumerate() {
            let weight = operator[bra][ket];
            if weight != ZERO {
                zip!(&mut mixed, source).for_each(|unzip!(m, s)| *m += weight * *s);
            }
        }
        accumulate_adjoint(&mut result, tensor[bra].as_ref(), mixed.as_ref());
    }
    result
}
