mod common;

use certified_circuits_core::backward::{Descent, OperatorPass};
use certified_circuits_core::certificate::{Method, Settings, certify_with};
use certified_circuits_core::circuit::{Circuit, Op};
use certified_circuits_core::cost::Meter;
use certified_circuits_core::cross::{count_nodes, expectation};
use certified_circuits_core::forward::{StatePass, untouched};
use certified_circuits_core::ledger::{NormBound, absolute_sum};
use certified_circuits_core::mps::{Mps, SiteTensor};
use certified_circuits_core::pauli::{PauliWord, Symbol};
use common::{
    distance, evolve, exact_value, expectation as dense_expectation, random_circuit,
    random_problem, random_word,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn exact_settings() -> Settings {
    Settings {
        max_bond: 1024,
        cutoff: 0.0,
        max_terms: usize::MAX,
        norm_bound: NormBound::default(),
    }
}

#[test]
fn untruncated_operator_pass_matches_the_statevector() {
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    for _ in 0..200 {
        let problem = random_problem(&mut rng, 2..=10, 1..=2);
        let result = certify_with(&problem, exact_settings(), Method::OperatorOnly).unwrap();
        assert!((result.estimate - exact_value(&problem)).abs() < 1e-10);
        assert!(result.half_width < 1e-7);
    }
}

#[test]
fn full_bond_state_pass_matches_the_statevector() {
    let mut rng = ChaCha8Rng::seed_from_u64(12);
    for _ in 0..100 {
        let problem = random_problem(&mut rng, 2..=9, 1..=5);
        let result = certify_with(&problem, exact_settings(), Method::StateOnly).unwrap();
        assert!((result.estimate - exact_value(&problem)).abs() < 1e-9);
        assert!(result.half_width < 1e-7);
    }
}

#[test]
fn recorded_state_error_covers_the_true_distance() {
    let mut rng = ChaCha8Rng::seed_from_u64(13);
    for _ in 0..150 {
        let qubits = rng.random_range(3..=8);
        let circuit = random_circuit(&mut rng, qubits, 4);
        let bond = rng.random_range(1..6);
        let initial = Mps::zero_state(qubits);
        let pass = StatePass::run(&circuit, &initial, bond, &mut Meter::unlimited())
            .unwrap()
            .unwrap();
        for depth in 0..=circuit.depth() {
            let checkpoint = pass.checkpoint(depth);
            let actual = distance(&checkpoint.state.amplitudes(), &evolve(&circuit, depth));
            assert!(actual <= checkpoint.error + 1e-10);
            assert!(checkpoint.state.norm() <= 1.0 + 1e-12);
            assert!(checkpoint.state.max_bond() <= bond);
        }
    }
}

#[test]
fn a_single_truncation_records_the_exact_distance() {
    let mut rng = ChaCha8Rng::seed_from_u64(14);
    let mut truncated = 0;
    for _ in 0..60 {
        let angle = || std::f64::consts::PI * 0.35;
        let axis = |q| PauliWord::single(q, Symbol::Y);
        let layer = vec![
            Op::Rotation {
                axis: axis(0),
                angle: angle(),
            },
            Op::Rotation {
                axis: axis(1),
                angle: rng.random_range(0.2..2.8),
            },
            Op::Cz { a: 0, b: 1 },
        ];
        let circuit = Circuit::new(2, vec![layer]).unwrap();
        let pass = StatePass::run(&circuit, &Mps::zero_state(2), 1, &mut Meter::unlimited())
            .unwrap()
            .unwrap();
        let actual = distance(&pass.last().state.amplitudes(), &evolve(&circuit, 1));
        assert!((actual - pass.last().error).abs() < 1e-12);
        truncated += usize::from(actual > 1e-3);
    }
    assert!(truncated > 40);
}

#[test]
fn replayed_frames_match_the_statevector() {
    let mut rng = ChaCha8Rng::seed_from_u64(15);
    for _ in 0..40 {
        let circuit = random_circuit(&mut rng, 6, 3);
        let mut meter = Meter::unlimited();
        let pass = StatePass::run(&circuit, &Mps::zero_state(6), 64, &mut meter)
            .unwrap()
            .unwrap();
        let layer = rng.random_range(0..3);
        let mut replay = pass.replay(&circuit, layer);
        let terms: Vec<_> = (0..30)
            .map(|_| (random_word(&mut rng, 6), rng.random_range(-1.0..1.0)))
            .collect();
        let mut state = evolve(&circuit, layer);
        for (offset, &op) in circuit.layers()[layer].iter().enumerate() {
            let frame = replay.frame(offset, &mut meter.cost).unwrap();
            let value = expectation(frame.state, &frame.locals, &terms, &mut Meter::unlimited())
                .unwrap()
                .unwrap();
            assert!((value - dense_expectation(&state, &terms)).abs() < 1e-9);
            common::apply_op(op, &mut state);
        }
    }
}

#[test]
fn cross_evaluator_matches_direct_contraction_on_truncated_states() {
    let mut rng = ChaCha8Rng::seed_from_u64(16);
    for _ in 0..60 {
        let circuit = random_circuit(&mut rng, 7, 3);
        let mut meter = Meter::unlimited();
        let pass = StatePass::run(&circuit, &Mps::zero_state(7), 4, &mut meter)
            .unwrap()
            .unwrap();
        let state = &pass.last().state;
        let terms: Vec<_> = (0..80)
            .map(|_| (random_word(&mut rng, 7), rng.random_range(-1.0..1.0)))
            .collect();
        let mut counted = Meter::unlimited();
        let value = expectation(state, &untouched(7), &terms, &mut counted)
            .unwrap()
            .unwrap();
        assert!((value - dense_expectation(&state.amplitudes(), &terms)).abs() < 1e-10);
        assert_eq!(counted.cost.tree_nodes, count_nodes(state, &terms));
    }
}

#[test]
fn qubits_are_tracked_through_long_range_gates() {
    let mut rng = ChaCha8Rng::seed_from_u64(17);
    for _ in 0..40 {
        let layers = (0..6)
            .map(|_| {
                let (a, b) = common::random_pair(&mut rng, 8);
                vec![
                    Op::H { qubit: a },
                    Op::Cx {
                        control: a,
                        target: b,
                    },
                    common::random_op(&mut rng, 8, 2.0),
                ]
            })
            .collect();
        let circuit = Circuit::new(8, layers).unwrap();
        let pass = StatePass::run(&circuit, &Mps::zero_state(8), 64, &mut Meter::unlimited())
            .unwrap()
            .unwrap();
        let state = &pass.last().state;
        for qubit in 0..8 {
            assert_eq!(state.qubit_at(state.site_of(qubit)), qubit);
        }
        assert!(distance(&state.amplitudes(), &evolve(&circuit, 6)) < 1e-10);
    }
}

#[test]
fn truncated_operator_passes_never_exceed_their_bound() {
    let mut rng = ChaCha8Rng::seed_from_u64(18);
    for _ in 0..2000 {
        let problem = random_problem(&mut rng, 3..=7, 1..=4);
        let settings = common::random_settings(&mut rng);
        let result = certify_with(&problem, settings, Method::OperatorOnly).unwrap();
        assert!((result.estimate - exact_value(&problem)).abs() <= result.half_width);
    }
}

#[test]
fn every_dropped_term_is_in_the_ledger() {
    let mut rng = ChaCha8Rng::seed_from_u64(19);
    for _ in 0..50 {
        let problem = random_problem(&mut rng, 5..=5, 3..=3);
        let settings = common::random_settings(&mut rng);
        let mut meter = Meter::unlimited();
        let mut pass = OperatorPass::new(
            &problem.circuit,
            &problem.observable,
            settings.cutoff,
            NormBound::AbsoluteSum,
            usize::MAX,
        );
        while pass.descend(&problem.circuit, &mut meter).unwrap() == Descent::Reached {}
        let recorded: f64 = pass.entries().iter().map(|e| absolute_sum(&e.terms)).sum();
        let deepest = pass.boundaries().last().unwrap();
        assert!((recorded - deepest.discarded).abs() < 1e-10);
        assert!(
            deepest
                .terms
                .iter()
                .all(|(_, c)| c.abs() >= settings.cutoff)
        );
        let mut total = 0.0;
        for entry in pass.entries() {
            let mut state = evolve(&problem.circuit, entry.layer);
            for &op in &problem.circuit.layers()[entry.layer][..entry.offset] {
                common::apply_op(op, &mut state);
            }
            total += dense_expectation(&state, &entry.terms);
        }
        total += dense_expectation(&common::zero_state(5), &deepest.terms);
        assert!((total - exact_value(&problem)).abs() < 1e-10);
    }
}

#[test]
fn initial_states_are_validated() {
    let site = |left, right, scale: f64| SiteTensor {
        left,
        right,
        entries: (0..2 * left * right)
            .map(|i| faer::c64::new(if i == 0 { scale } else { 0.0 }, 0.0))
            .collect(),
    };
    assert!(Mps::from_tensors(&[site(1, 1, 1.0), site(1, 1, 1.0)]).is_ok());
    assert!(Mps::from_tensors(&[site(1, 1, 0.5)]).is_err());
    assert!(Mps::from_tensors(&[site(1, 1, f64::NAN)]).is_err());
    assert!(Mps::from_tensors(&[site(1, 2, 1.0), site(1, 1, 1.0)]).is_err());
}
