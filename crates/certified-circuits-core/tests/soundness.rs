mod common;

use certified_circuits_core::certificate::{Certificate, Method, certify_with};
use certified_circuits_core::planner::{Budget, certify};
use common::{
    certificate_is_violated, exact_value, random_problem, random_settings, state_ledger_is_violated,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const INSTANCES: u64 = 20_000;
const THREADS: u64 = 4;

#[test]
fn no_certificate_is_ever_violated() {
    let violations: u64 = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..THREADS)
            .map(|worker| {
                scope.spawn(move || {
                    (0..INSTANCES / THREADS)
                        .filter(|&index| violates(worker * INSTANCES + index))
                        .count() as u64
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).sum()
    });
    assert_eq!(violations, 0);
}

fn violates(seed: u64) -> bool {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let largest = if seed.is_multiple_of(10) { 10 } else { 7 };
    let problem = random_problem(&mut rng, 4..=largest, 1..=4);
    let settings = random_settings(&mut rng);
    let method = Method::ALL[(seed % 4) as usize];
    let certificate = certify_with(&problem, settings, method).unwrap();
    certificate.verify().unwrap();
    certificate_is_violated(&problem, &certificate)
        || state_ledger_is_violated(&problem, settings.max_bond)
}

#[test]
fn the_product_certificate_is_never_wider_than_the_others() {
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    for _ in 0..300 {
        let problem = random_problem(&mut rng, 4..=7, 1..=4);
        let settings = random_settings(&mut rng);
        let widths = Method::ALL.map(|m| certify_with(&problem, settings, m).unwrap().half_width);
        assert!(widths[..3].iter().all(|&width| widths[3] <= width + 1e-12));
    }
}

#[test]
fn planned_labels_agree_with_the_exact_sign() {
    let mut rng = ChaCha8Rng::seed_from_u64(2);
    let mut certified = 0;
    for _ in 0..400 {
        let problem = random_problem(&mut rng, 4..=9, 1..=4);
        let outcome = certify(&problem, Budget::default()).unwrap();
        let exact = exact_value(&problem);
        assert!(outcome.lower - 1e-12 <= exact && exact <= outcome.upper + 1e-12);
        if let Some(label) = outcome.label {
            assert_eq!(f64::from(label), exact.signum());
            certified += 1;
        }
    }
    assert!(certified > 350);
}

#[test]
fn budgets_are_respected_and_reproducible() {
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let problem = random_problem(&mut rng, 10..=10, 4..=4);
    let budget = Budget {
        seconds: 1e-4,
        ..Budget::default()
    };
    let outcome = certify(&problem, budget).unwrap();
    assert!(outcome.cost.seconds() < 0.1);
    assert_eq!(outcome, certify(&problem, budget).unwrap());
}

#[test]
fn stored_certificates_verify_and_tampering_is_noticed() {
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let problem = random_problem(&mut rng, 6..=6, 3..=3);
    let settings = random_settings(&mut rng);
    let certificate = certify_with(&problem, settings, Method::Product).unwrap();
    let text = serde_json::to_string(&certificate).unwrap();
    let restored: Certificate = serde_json::from_str(&text).unwrap();
    restored.verify().unwrap();

    let mut narrowed = restored.clone();
    narrowed.half_width *= 0.5;
    assert!(narrowed.verify().is_err());
    let mut relabeled = restored.clone();
    relabeled.label = Some(if restored.label == Some(1) { -1 } else { 1 });
    assert!(relabeled.verify().is_err());
    let mut poisoned = restored;
    poisoned.meeting.state_error = f64::NAN;
    assert!(poisoned.verify().is_err());
}
