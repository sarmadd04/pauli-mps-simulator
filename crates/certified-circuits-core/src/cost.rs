use serde::{Deserialize, Serialize};
use std::ops::AddAssign;

const SECONDS_PER_TERM_UPDATE: f64 = 4.0e-8;
const SECONDS_PER_BOUNDED_TERM: f64 = 5.0e-7;
const SECONDS_PER_DECOMPOSITION: f64 = 3.0e-5;
const SECONDS_PER_DECOMPOSITION_OPERATION: f64 = 1.5e-9;
const SECONDS_PER_TREE_NODE: f64 = 1.3e-6;
const SECONDS_PER_CONTRACTION_OPERATION: f64 = 1.0e-10;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Cost {
    pub term_updates: u64,
    pub bounded_terms: u64,
    pub decompositions: u64,
    pub decomposition_operations: u64,
    pub tree_nodes: u64,
    pub contraction_operations: u64,
}

impl Cost {
    pub fn seconds(&self) -> f64 {
        self.term_updates as f64 * SECONDS_PER_TERM_UPDATE
            + self.bounded_terms as f64 * SECONDS_PER_BOUNDED_TERM
            + self.decompositions as f64 * SECONDS_PER_DECOMPOSITION
            + self.decomposition_operations as f64 * SECONDS_PER_DECOMPOSITION_OPERATION
            + self.tree_nodes as f64 * SECONDS_PER_TREE_NODE
            + self.contraction_operations as f64 * SECONDS_PER_CONTRACTION_OPERATION
    }

    pub fn record_decomposition(&mut self, rows: usize, columns: usize) {
        let (long, short) = (rows.max(columns) as u64, rows.min(columns) as u64);
        self.decompositions += 1;
        self.decomposition_operations += 8 * long * short * short;
    }

    pub fn record_product(&mut self, rows: usize, inner: usize, columns: usize) {
        self.contraction_operations += 8 * (rows * inner * columns) as u64;
    }
}

impl AddAssign for Cost {
    fn add_assign(&mut self, other: Self) {
        self.term_updates += other.term_updates;
        self.bounded_terms += other.bounded_terms;
        self.decompositions += other.decompositions;
        self.decomposition_operations += other.decomposition_operations;
        self.tree_nodes += other.tree_nodes;
        self.contraction_operations += other.contraction_operations;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Meter {
    pub cost: Cost,
    limit: f64,
}

impl Meter {
    pub fn unlimited() -> Self {
        Self::with_limit(f64::INFINITY)
    }

    pub fn with_limit(seconds: f64) -> Self {
        Self {
            cost: Cost::default(),
            limit: seconds,
        }
    }

    pub fn capped(self, seconds: f64) -> Self {
        Self {
            limit: self.limit.min(self.cost.seconds() + seconds),
            ..self
        }
    }

    pub fn exhausted(&self) -> bool {
        self.cost.seconds() >= self.limit
    }

    pub fn remaining(&self) -> f64 {
        self.limit - self.cost.seconds()
    }
}
