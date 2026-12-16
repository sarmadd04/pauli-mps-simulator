use crate::cost::Cost;
use crate::error::{Result, finite};
use crate::fault::{Fault, active};
use crate::mps::{Mps, PairBlock, Sweep};
use crate::pauli::PauliWord;
use crate::pauli_sum::PauliSum;
use serde::{Deserialize, Serialize};

pub const DEFAULT_POOL: usize = 48;

pub struct DiscardPermit(());

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormBound {
    Cliques { pool: usize },
    AbsoluteSum,
}

impl Default for NormBound {
    fn default() -> Self {
        Self::Cliques { pool: DEFAULT_POOL }
    }
}

impl NormBound {
    pub fn of(self, terms: &[(PauliWord, f64)]) -> f64 {
        match self {
            Self::AbsoluteSum => absolute_sum(terms),
            Self::Cliques { pool } => {
                let mut total = 0.0;
                visit_cliques(terms, pool, |clique| {
                    total += clique.iter().map(|(_, c)| c * c).sum::<f64>().sqrt();
                });
                total
            }
        }
    }
}

pub fn absolute_sum(terms: &[(PauliWord, f64)]) -> f64 {
    terms.iter().map(|(_, c)| c.abs()).sum()
}

pub fn anticommuting_cliques(
    terms: &[(PauliWord, f64)],
    pool: usize,
) -> Vec<Vec<(PauliWord, f64)>> {
    let mut cliques = Vec::new();
    visit_cliques(terms, pool, |clique| cliques.push(clique.to_vec()));
    cliques
}

fn visit_cliques(
    terms: &[(PauliWord, f64)],
    pool: usize,
    mut visit: impl FnMut(&[(PauliWord, f64)]),
) {
    let mut ordered = terms.to_vec();
    ordered.sort_unstable_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then(a.0.cmp(&b.0)));
    let pool = pool.max(1);
    let mut heads = vec![PauliWord::default(); pool];
    let mut open: Vec<Vec<(PauliWord, f64)>> = vec![Vec::new(); pool];
    let (mut oldest, mut count) = (0, 0);
    for term in ordered {
        let accepts = |slot: &usize| {
            !heads[*slot].commutes_with(term.0)
                && open[*slot][1..]
                    .iter()
                    .all(|(word, _)| !word.commutes_with(term.0))
        };
        let home = (oldest..count).chain(0..oldest).find(accepts);
        let slot = home.unwrap_or_else(|| {
            if count < pool {
                count += 1;
                return count - 1;
            }
            let recycled = oldest;
            oldest = (oldest + 1) % pool;
            visit(&open[recycled]);
            open[recycled].clear();
            recycled
        });
        if open[slot].is_empty() {
            heads[slot] = term.0;
        }
        open[slot].push(term);
    }
    open[..count].iter().for_each(|clique| visit(clique));
}

#[derive(Clone, Debug)]
pub struct DiscardedTerms {
    pub layer: usize,
    pub offset: usize,
    pub terms: Vec<(PauliWord, f64)>,
    pub bound: f64,
}

#[derive(Clone, Debug)]
pub struct OperatorLedger {
    cutoff: f64,
    norm_bound: NormBound,
    entries: Vec<DiscardedTerms>,
    total: f64,
}

impl OperatorLedger {
    pub fn new(cutoff: f64, norm_bound: NormBound) -> Self {
        Self {
            cutoff,
            norm_bound,
            entries: Vec::new(),
            total: 0.0,
        }
    }

    #[must_use = "the returned bound is the price of the discarded terms"]
    pub fn discard(
        &mut self,
        sum: &mut PauliSum,
        layer: usize,
        offset: usize,
        cost: &mut Cost,
    ) -> Result<f64> {
        let mut terms = sum.extract_below(&DiscardPermit(()), self.cutoff);
        if active(Fault::SkipDiscardedTerm) {
            terms.sort_unstable_by(|a, b| a.1.abs().total_cmp(&b.1.abs()));
            terms.pop();
        }
        if terms.is_empty() {
            return Ok(0.0);
        }
        cost.bounded_terms += terms.len() as u64;
        let bound = finite(self.norm_bound.of(&terms), "operator error")?;
        self.total += bound;
        self.entries.push(DiscardedTerms {
            layer,
            offset,
            terms,
            bound,
        });
        Ok(bound)
    }

    pub fn entries(&self) -> &[DiscardedTerms] {
        &self.entries
    }

    pub fn total(&self) -> f64 {
        self.total
    }

    pub fn norm_bound(&self) -> NormBound {
        self.norm_bound
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StateLedger {
    total: f64,
}

impl StateLedger {
    pub fn starting_from(total: f64) -> Self {
        Self { total }
    }

    #[must_use = "the returned distance is the price of the discarded singular values"]
    pub fn split(
        &mut self,
        state: &mut Mps,
        pair: &PairBlock,
        max_bond: usize,
        sweep: Sweep,
        cost: &mut Cost,
    ) -> Result<f64> {
        let distance = state.split_pair(&DiscardPermit(()), pair, max_bond, sweep, cost)?;
        self.total += finite(distance, "state error")?;
        Ok(distance)
    }

    pub fn total(&self) -> f64 {
        self.total
    }
}
