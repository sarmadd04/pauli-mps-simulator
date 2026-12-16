use certified_circuits_core::backward::{Descent, OperatorPass};
use certified_circuits_core::circuit::{Circuit, Observable, Op};
use certified_circuits_core::cost::Meter;
use certified_circuits_core::cross::expectation;
use certified_circuits_core::forward::{StatePass, untouched};
use certified_circuits_core::ledger::NormBound;
use certified_circuits_core::mps::Mps;
use certified_circuits_core::pauli::PauliWord;
use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::hint::black_box;

const QUBITS: usize = 12;
const MAX_TERMS: usize = 500_000;

fn varying_circuit(depth: usize) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let layers = (0..depth)
        .map(|layer| {
            let reach = 1 + layer % (QUBITS / 2 - 1);
            let rotations = (0..QUBITS).flat_map(|qubit| {
                let bit = 1u64 << qubit;
                [(bit, 0), (bit, bit), (0, bit)].map(|(x, z)| PauliWord { x, z })
            });
            let mut gates: Vec<Op> = rotations
                .map(|axis| Op::Rotation {
                    axis,
                    angle: rng.random_range(-0.6..0.6),
                })
                .collect();
            gates.extend((0..QUBITS).map(|a| Op::Cz {
                a,
                b: (a + reach) % QUBITS,
            }));
            gates
        })
        .collect();
    Circuit::new(QUBITS, layers).expect("the benchmark circuit is valid")
}

fn observable() -> Observable {
    Observable::new(vec![(PauliWord { x: 0, z: 1 }, 1.0)]).expect("one finite term")
}

fn operator_pass(circuit: &Circuit, cutoff: f64, bound: NormBound) -> (OperatorPass, u64) {
    let mut meter = Meter::unlimited();
    let mut pass = OperatorPass::new(circuit, &observable(), cutoff, bound, MAX_TERMS);
    while pass.descend(circuit, &mut meter).expect("finite bounds") == Descent::Reached {}
    (pass, meter.cost.term_updates)
}

fn backward(criterion: &mut Criterion) {
    let circuit = varying_circuit(6);
    let mut group = criterion.benchmark_group("operator pass");
    group.sample_size(10);
    for (name, bound) in [
        ("cliques", NormBound::default()),
        ("absolute sum", NormBound::AbsoluteSum),
    ] {
        let (_, updates) = operator_pass(&circuit, 3e-4, bound);
        group.throughput(Throughput::Elements(updates));
        group.bench_function(name, |bencher| {
            bencher.iter(|| black_box(operator_pass(&circuit, 3e-4, bound)));
        });
    }
    group.finish();
}

fn forward(criterion: &mut Criterion) {
    let circuit = varying_circuit(6);
    let mut group = criterion.benchmark_group("state pass");
    group.sample_size(10);
    for bond in [8, 32] {
        group.bench_function(format!("bond {bond}"), |bencher| {
            bencher.iter_batched(
                || Mps::zero_state(QUBITS),
                |initial| StatePass::run(&circuit, &initial, bond, &mut Meter::unlimited()),
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn cross(criterion: &mut Criterion) {
    let circuit = varying_circuit(6);
    let initial = Mps::zero_state(QUBITS);
    let states = StatePass::run(&circuit, &initial, 16, &mut Meter::unlimited())
        .expect("valid circuit")
        .expect("no limit");
    let (pass, _) = operator_pass(&circuit, 3e-3, NormBound::default());
    let boundary = &pass.boundaries()[3];
    let locals = untouched(QUBITS);
    let state = &states.checkpoint(boundary.layer).state;
    let mut group = criterion.benchmark_group("cross evaluator");
    group.throughput(Throughput::Elements(boundary.terms.len() as u64));
    group.bench_function("bond 16", |bencher| {
        bencher.iter(|| {
            black_box(expectation(
                state,
                &locals,
                &boundary.terms,
                &mut Meter::unlimited(),
            ))
        });
    });
    group.finish();
}

criterion_group!(benches, backward, forward, cross);
criterion_main!(benches);
