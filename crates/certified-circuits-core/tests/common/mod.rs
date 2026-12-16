#![allow(dead_code)]

use certified_circuits_core::certificate::{Certificate, Problem, Settings};
use certified_circuits_core::circuit::{Circuit, Observable, Op};
use certified_circuits_core::cost::Meter;
use certified_circuits_core::forward::StatePass;
use certified_circuits_core::ledger::NormBound;
use certified_circuits_core::pauli::{PauliWord, Symbol};
use faer::{Mat, Side, c64};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

pub type State = Vec<c64>;

pub fn zero_state(qubits: usize) -> State {
    let mut state = vec![c64::new(0.0, 0.0); 1 << qubits];
    state[0] = c64::new(1.0, 0.0);
    state
}

pub fn apply_word(word: PauliWord, state: &[c64]) -> State {
    let mut image = vec![c64::new(0.0, 0.0); state.len()];
    let phases = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)].map(|(r, i)| c64::new(r, i));
    for (index, &amplitude) in state.iter().enumerate() {
        let index = index as u64;
        let signs = 2 * (word.z & index).count_ones() + (word.x & word.z).count_ones();
        image[(index ^ word.x) as usize] = amplitude * phases[(signs % 4) as usize];
    }
    image
}

pub fn apply_op(op: Op, state: &mut State) {
    match op {
        Op::Rotation { axis, angle } => {
            let image = apply_word(axis, state);
            let (sine, cosine) = (angle / 2.0).sin_cos();
            for (amplitude, rotated) in state.iter_mut().zip(image) {
                *amplitude = *amplitude * cosine - c64::new(0.0, sine) * rotated;
            }
        }
        Op::Cz { a, b } => {
            for (index, amplitude) in state.iter_mut().enumerate() {
                if (index >> a) & (index >> b) & 1 == 1 {
                    *amplitude = -*amplitude;
                }
            }
        }
        Op::Cx { control, target } => {
            for index in 0..state.len() {
                if (index >> control) & 1 == 1 && (index >> target) & 1 == 0 {
                    state.swap(index, index | (1 << target));
                }
            }
        }
        Op::H { qubit } => {
            for index in 0..state.len() {
                if (index >> qubit) & 1 == 0 {
                    let (a, b) = (state[index], state[index | (1 << qubit)]);
                    state[index] = (a + b) * std::f64::consts::FRAC_1_SQRT_2;
                    state[index | (1 << qubit)] = (a - b) * std::f64::consts::FRAC_1_SQRT_2;
                }
            }
        }
    }
}

pub fn evolve(circuit: &Circuit, depth: usize) -> State {
    let mut state = zero_state(circuit.qubits());
    for &op in circuit.layers()[..depth].iter().flatten() {
        apply_op(op, &mut state);
    }
    state
}

pub fn inner(a: &[c64], b: &[c64]) -> c64 {
    a.iter()
        .zip(b)
        .fold(c64::new(0.0, 0.0), |sum, (x, y)| sum + x.conj() * *y)
}

pub fn expectation(state: &[c64], terms: &[(PauliWord, f64)]) -> f64 {
    terms
        .iter()
        .map(|&(word, coefficient)| coefficient * inner(state, &apply_word(word, state)).re)
        .sum()
}

pub fn exact_value(problem: &Problem) -> f64 {
    let state = evolve(&problem.circuit, problem.circuit.depth());
    expectation(&state, problem.observable.terms())
}

pub fn distance(a: &[c64], b: &[c64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

pub fn dense(qubits: usize, terms: &[(PauliWord, f64)]) -> Mat<c64> {
    let size = 1 << qubits;
    let mut matrix = Mat::zeros(size, size);
    for column in 0..size {
        let mut basis = vec![c64::new(0.0, 0.0); size];
        basis[column] = c64::new(1.0, 0.0);
        for &(word, coefficient) in terms {
            for (row, value) in apply_word(word, &basis).into_iter().enumerate() {
                matrix[(row, column)] += value * coefficient;
            }
        }
    }
    matrix
}

pub fn operator_norm(qubits: usize, terms: &[(PauliWord, f64)]) -> f64 {
    dense(qubits, terms)
        .self_adjoint_eigenvalues(Side::Lower)
        .unwrap()
        .iter()
        .fold(0.0, |largest: f64, value| largest.max(value.abs()))
}

pub fn random_word(rng: &mut ChaCha8Rng, qubits: usize) -> PauliWord {
    let mask = u64::MAX >> (64 - qubits);
    PauliWord::new(rng.random::<u64>() & mask, rng.random::<u64>() & mask)
}

pub fn random_pair(rng: &mut ChaCha8Rng, qubits: usize) -> (usize, usize) {
    let a = rng.random_range(0..qubits);
    let b = (a + rng.random_range(1..qubits)) % qubits;
    (a, b)
}

pub fn random_symbol(rng: &mut ChaCha8Rng) -> Symbol {
    [Symbol::X, Symbol::Y, Symbol::Z][rng.random_range(0..3)]
}

pub fn random_op(rng: &mut ChaCha8Rng, qubits: usize, spread: f64) -> Op {
    let qubit = rng.random_range(0..qubits);
    let angle = spread * rng.random_range(-1.0..1.0);
    let (a, b) = random_pair(rng, qubits);
    match rng.random_range(0..10) {
        0..=4 => Op::Rotation {
            axis: PauliWord::single(qubit, random_symbol(rng)),
            angle,
        },
        5 => {
            let first = PauliWord::single(a, random_symbol(rng));
            let second = PauliWord::single(b, random_symbol(rng));
            Op::Rotation {
                axis: PauliWord::new(first.x | second.x, first.z | second.z),
                angle,
            }
        }
        6 | 7 => Op::Cz { a, b },
        8 => Op::Cx {
            control: a,
            target: b,
        },
        _ => Op::H { qubit },
    }
}

pub fn random_circuit(rng: &mut ChaCha8Rng, qubits: usize, layers: usize) -> Circuit {
    let spread = [0.4, 1.2, std::f64::consts::PI][rng.random_range(0..3)];
    let layers = (0..layers)
        .map(|_| {
            (0..2 * qubits)
                .map(|_| random_op(rng, qubits, spread))
                .collect()
        })
        .collect();
    Circuit::new(qubits, layers).unwrap()
}

pub fn random_observable(rng: &mut ChaCha8Rng, qubits: usize) -> Observable {
    let count = rng.random_range(1..4);
    let mut terms = vec![(
        PauliWord::single(rng.random_range(0..qubits), Symbol::Z),
        1.0,
    )];
    for _ in 1..count {
        terms.push((random_word(rng, qubits), rng.random_range(-0.5..0.5)));
    }
    Observable::new(terms).unwrap()
}

pub fn random_problem(
    rng: &mut ChaCha8Rng,
    qubits: std::ops::RangeInclusive<usize>,
    layers: std::ops::RangeInclusive<usize>,
) -> Problem {
    let qubits = rng.random_range(qubits);
    let layers = rng.random_range(layers);
    let circuit = random_circuit(rng, qubits, layers);
    let observable = random_observable(rng, qubits);
    Problem::new(circuit, observable, None, 0.0).unwrap()
}

pub fn random_settings(rng: &mut ChaCha8Rng) -> Settings {
    Settings {
        max_bond: rng.random_range(1..9),
        cutoff: 10f64.powf(rng.random_range(-4.0..-0.5)),
        max_terms: 1_000_000,
        norm_bound: if rng.random_bool(0.2) {
            NormBound::AbsoluteSum
        } else {
            NormBound::Cliques {
                pool: rng.random_range(1..49),
            }
        },
    }
}

pub fn state_ledger_is_violated(problem: &Problem, max_bond: usize) -> bool {
    let pass = StatePass::run(
        &problem.circuit,
        &problem.initial,
        max_bond,
        &mut Meter::unlimited(),
    );
    let Ok(Some(pass)) = pass else {
        return false;
    };
    let last = pass.last();
    let exact = evolve(&problem.circuit, problem.circuit.depth());
    distance(&last.state.amplitudes(), &exact) > last.error + 1e-9
}

pub fn certificate_is_violated(problem: &Problem, certificate: &Certificate) -> bool {
    (certificate.estimate - exact_value(problem)).abs() > certificate.half_width
}
