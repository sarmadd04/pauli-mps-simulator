use crate::circuit::{Circuit, Observable, Op};
use crate::cost::Meter;
use crate::error::Result;
use crate::ledger::{DiscardedTerms, NormBound, OperatorLedger};
use crate::pauli::PauliWord;
use crate::pauli_sum::PauliSum;

#[derive(Clone, Debug)]
pub struct Boundary {
    pub layer: usize,
    pub terms: Vec<(PauliWord, f64)>,
    pub norm: f64,
    pub discarded: f64,
}

#[derive(Clone, Debug)]
pub struct OperatorPass {
    sum: PauliSum,
    ledger: OperatorLedger,
    boundaries: Vec<Boundary>,
    max_terms: usize,
    observable_norm: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Descent {
    Reached,
    Stopped,
}

impl OperatorPass {
    pub fn new(
        circuit: &Circuit,
        observable: &Observable,
        cutoff: f64,
        norm_bound: NormBound,
        max_terms: usize,
    ) -> Self {
        let observable_norm = norm_bound.of(observable.terms());
        let sum = PauliSum::from_observable(observable);
        let last = Boundary {
            layer: circuit.depth(),
            terms: sum.terms(),
            norm: observable_norm,
            discarded: 0.0,
        };
        Self {
            sum,
            ledger: OperatorLedger::new(cutoff, norm_bound),
            boundaries: vec![last],
            max_terms,
            observable_norm,
        }
    }

    pub fn descend(&mut self, circuit: &Circuit, meter: &mut Meter) -> Result<Descent> {
        let current = self.boundaries[self.boundaries.len() - 1].layer;
        if current == 0 {
            return Ok(Descent::Stopped);
        }
        let layer = current - 1;
        for (offset, &op) in circuit.layers()[layer].iter().enumerate().rev() {
            meter.cost.term_updates += self.sum.len() as u64;
            self.sum.conjugate(op);
            if matches!(op, Op::Rotation { .. }) {
                let _ = self
                    .ledger
                    .discard(&mut self.sum, layer, offset, &mut meter.cost)?;
            }
            if self.sum.len() > self.max_terms || meter.exhausted() {
                return Ok(Descent::Stopped);
            }
        }
        let terms = self.sum.terms();
        meter.cost.bounded_terms += terms.len() as u64;
        let direct = self.ledger.norm_bound().of(&terms);
        self.boundaries.push(Boundary {
            layer,
            norm: direct.min(self.observable_norm + self.ledger.total()),
            terms,
            discarded: self.ledger.total(),
        });
        Ok(Descent::Reached)
    }

    pub fn boundaries(&self) -> &[Boundary] {
        &self.boundaries
    }

    pub fn entries(&self) -> &[DiscardedTerms] {
        self.ledger.entries()
    }

    pub fn observable_norm(&self) -> f64 {
        self.observable_norm
    }
}
