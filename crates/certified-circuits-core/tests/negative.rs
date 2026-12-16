mod common;

use certified_circuits_core::certificate::{Method, certify_with};
use certified_circuits_core::{Fault, with_fault};
use common::{certificate_is_violated, random_problem, random_settings, state_ledger_is_violated};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn violations(fault: Fault, methods: [Method; 2]) -> usize {
    (0..1500u64)
        .filter(|&seed| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let problem = random_problem(&mut rng, 4..=6, 2..=4);
            let settings = random_settings(&mut rng);
            let method = methods[(seed % 2) as usize];
            with_fault(fault, || {
                state_ledger_is_violated(&problem, settings.max_bond)
                    || certify_with(&problem, settings, method)
                        .is_ok_and(|certificate| certificate_is_violated(&problem, &certificate))
            })
        })
        .count()
}

#[test]
fn skipping_a_discarded_term_is_caught() {
    let methods = [Method::OperatorOnly, Method::Product];
    assert!(violations(Fault::SkipDiscardedTerm, methods) > 0);
}

#[test]
fn renormalizing_after_truncation_is_caught() {
    let methods = [Method::StateOnly, Method::Product];
    assert!(violations(Fault::RenormalizeAfterTruncation, methods) > 0);
}

#[test]
fn misplacing_the_orthogonality_center_is_caught() {
    let methods = [Method::StateOnly, Method::Product];
    assert!(violations(Fault::MisplaceOrthogonalityCenter, methods) > 0);
}
