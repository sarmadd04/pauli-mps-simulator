mod common;

use certified_circuits_core::circuit::{Circuit, Observable, Op, conjugate_clifford};
use certified_circuits_core::ledger::{NormBound, absolute_sum, anticommuting_cliques};
use certified_circuits_core::pauli::{PauliWord, Symbol};
use certified_circuits_core::pauli_sum::PauliSum;
use common::{apply_op, apply_word, dense, distance, operator_norm, random_word};
use faer::c64;
use proptest::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

const PHASES: [(f64, f64); 4] = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];

fn two_qubit_words() -> Vec<PauliWord> {
    (0..16)
        .map(|bits| PauliWord::new(bits & 3, bits >> 2))
        .collect()
}

fn close(a: &faer::Mat<c64>, b: &faer::Mat<c64>) -> bool {
    (a - b).norm_max() < 1e-12
}

fn dense_op(qubits: usize, op: Op) -> faer::Mat<c64> {
    let size = 1 << qubits;
    let mut matrix = faer::Mat::zeros(size, size);
    for column in 0..size {
        let mut basis = vec![c64::new(0.0, 0.0); size];
        basis[column] = c64::new(1.0, 0.0);
        apply_op(op, &mut basis);
        for (row, value) in basis.into_iter().enumerate() {
            matrix[(row, column)] = value;
        }
    }
    matrix
}

#[test]
fn products_and_commutation_match_dense_matrices() {
    for a in two_qubit_words() {
        for b in two_qubit_words() {
            let (left, right) = (dense(2, &[(a, 1.0)]), dense(2, &[(b, 1.0)]));
            let product = &left * &right;
            let reversed = &right * &left;
            let (word, phase) = a.times(b);
            let (re, im) = PHASES[phase as usize];
            let expected = dense(2, &[(word, 1.0)]) * faer::Scale(c64::new(re, im));
            assert!(close(&product, &expected));
            assert_eq!(a.commutes_with(b), close(&product, &reversed));
        }
    }
}

#[test]
fn every_conjugation_rule_matches_dense_matrices() {
    let mut ops = vec![
        Op::Cz { a: 0, b: 1 },
        Op::Cx {
            control: 0,
            target: 1,
        },
        Op::Cx {
            control: 1,
            target: 0,
        },
        Op::H { qubit: 0 },
        Op::H { qubit: 1 },
    ];
    for axis in two_qubit_words().into_iter().skip(1) {
        ops.push(Op::Rotation { axis, angle: 0.731 });
    }
    let mut checked = 0;
    for op in ops {
        let gate = dense_op(2, op);
        for word in two_qubit_words() {
            let expected = gate.adjoint() * dense(2, &[(word, 1.0)]) * &gate;
            let observable = Observable::new(vec![(word, 1.0)]).unwrap();
            let mut sum = PauliSum::from_observable(&observable);
            sum.conjugate(op);
            assert!(
                close(&dense(2, &sum.terms()), &expected),
                "{op:?} on {word:?}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 320);
}

#[test]
fn words_round_trip_through_text() {
    let word = PauliWord::parse("XIYZ").unwrap();
    assert_eq!(word.display(4), "XIYZ");
    assert_eq!(word.weight(), 3);
    assert_eq!(word.symbol(2), Symbol::Y);
    assert!(PauliWord::parse("XQ").is_err());
    assert!(PauliWord::parse("").is_err());
}

#[test]
fn malformed_circuits_are_rejected() {
    let axis = PauliWord::single(0, Symbol::X);
    let rejects = |qubits, op| Circuit::new(qubits, vec![vec![op]]).is_err();
    assert!(rejects(2, Op::Cz { a: 0, b: 2 }));
    assert!(rejects(2, Op::Cz { a: 1, b: 1 }));
    assert!(rejects(65, Op::H { qubit: 0 }));
    assert!(rejects(
        2,
        Op::Rotation {
            axis,
            angle: f64::NAN
        }
    ));
    assert!(rejects(
        4,
        Op::Rotation {
            axis: PauliWord::new(7, 0),
            angle: 0.1
        }
    ));
    assert!(rejects(
        4,
        Op::Rotation {
            axis: PauliWord::IDENTITY,
            angle: 0.1
        }
    ));
}

fn weighted_terms(seed: u64, qubits: usize, count: usize) -> Vec<(PauliWord, f64)> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut terms = std::collections::BTreeMap::new();
    for _ in 0..count {
        terms.insert(random_word(&mut rng, qubits), rng.random_range(-1.0..1.0));
    }
    terms.into_iter().collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn cliques_anticommute_and_lose_nothing(seed: u64, count in 1usize..200, pool in 1usize..60) {
        let terms = weighted_terms(seed, 8, count);
        let cliques = anticommuting_cliques(&terms, pool);
        for clique in &cliques {
            prop_assert!(clique.len() <= 17);
            for (i, a) in clique.iter().enumerate() {
                prop_assert!(clique[i + 1..].iter().all(|b| !a.0.commutes_with(b.0)));
            }
        }
        let mut regrouped: Vec<_> = cliques.into_iter().flatten().collect();
        regrouped.sort_by_key(|term| term.0);
        prop_assert_eq!(regrouped, terms);
    }

    #[test]
    fn clique_bound_lies_between_the_norm_and_the_absolute_sum(
        seed: u64, qubits in 1usize..6, count in 1usize..60,
    ) {
        let terms = weighted_terms(seed, qubits, count);
        let bound = NormBound::default().of(&terms);
        prop_assert!(bound >= operator_norm(qubits, &terms) - 1e-10);
        prop_assert!(bound <= absolute_sum(&terms) + 1e-12);
    }

    #[test]
    fn conjugation_preserves_the_squared_norm(seed: u64) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let observable = common::random_observable(&mut rng, 6);
        let mut sum = PauliSum::from_observable(&observable);
        let before = sum.squared_norm();
        for _ in 0..40 {
            sum.conjugate(common::random_op(&mut rng, 6, 3.0));
        }
        prop_assert!((sum.squared_norm() - before).abs() < 1e-10);
    }

    #[test]
    fn clifford_images_stay_hermitian_words(x in 0u64..64, z in 0u64..64) {
        let word = PauliWord::new(x, z);
        let op = Op::Cx { control: 1, target: 4 };
        let (image, flipped) = conjugate_clifford(op, word);
        let (back, flipped_back) = conjugate_clifford(op, image);
        prop_assert_eq!(back, word);
        prop_assert_eq!(flipped, flipped_back);
    }
}

#[test]
fn clique_bound_holds_at_eight_qubits() {
    for seed in 0..4 {
        let terms = weighted_terms(seed, 8, 120);
        assert!(NormBound::default().of(&terms) >= operator_norm(8, &terms) - 1e-10);
    }
}

#[test]
fn anticommuting_sets_have_the_expected_norm() {
    let terms = [("XI", 0.3), ("YI", -0.4), ("ZI", 1.2)]
        .map(|(text, c)| (PauliWord::parse(text).unwrap(), c));
    let expected = (0.09f64 + 0.16 + 1.44).sqrt();
    assert!((NormBound::default().of(&terms) - expected).abs() < 1e-12);
    assert!((operator_norm(2, &terms) - expected).abs() < 1e-12);
}

#[test]
fn dense_reference_applies_words_as_unitaries() {
    let state = common::zero_state(3);
    let word = PauliWord::parse("XYZ").unwrap();
    let twice = apply_word(word, &apply_word(word, &state));
    assert!(distance(&twice, &state) < 1e-15);
}
