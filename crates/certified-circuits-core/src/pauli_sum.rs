use crate::circuit::{Observable, Op, conjugate_clifford};
use crate::ledger::DiscardPermit;
use crate::pauli::PauliWord;

const VACANT: u32 = u32::MAX;

#[derive(Clone, Debug, Default)]
pub struct PauliSum {
    words: Vec<PauliWord>,
    coefficients: Vec<f64>,
    slots: Vec<u32>,
    indexed: bool,
    incoming: Vec<(PauliWord, f64)>,
}

fn scramble(word: PauliWord) -> usize {
    let mixed = word
        .x
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(31)
        .wrapping_add(word.z)
        .wrapping_mul(0xD6E8_FEB8_6659_FD93);
    (mixed ^ (mixed >> 32)) as usize
}

impl PauliSum {
    pub fn from_observable(observable: &Observable) -> Self {
        let mut sum = Self::default();
        sum.rebuild_index(observable.terms().len());
        for &(word, coefficient) in observable.terms() {
            sum.add(word, coefficient);
        }
        sum
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (PauliWord, f64)> + '_ {
        self.words
            .iter()
            .copied()
            .zip(self.coefficients.iter().copied())
    }

    pub fn terms(&self) -> Vec<(PauliWord, f64)> {
        self.iter().collect()
    }

    pub fn squared_norm(&self) -> f64 {
        self.coefficients.iter().map(|c| c * c).sum()
    }

    pub fn conjugate(&mut self, op: Op) {
        match op {
            Op::Rotation { axis, angle } => self.rotate(axis, angle),
            clifford => {
                for (word, coefficient) in self.words.iter_mut().zip(&mut self.coefficients) {
                    let (image, flipped) = conjugate_clifford(clifford, *word);
                    *word = image;
                    if flipped {
                        *coefficient = -*coefficient;
                    }
                }
                self.indexed = false;
            }
        }
    }

    fn rotate(&mut self, axis: PauliWord, angle: f64) {
        let (sine, cosine) = angle.sin_cos();
        self.incoming.clear();
        for (word, coefficient) in self.words.iter().zip(&mut self.coefficients) {
            if !word.commutes_with(axis) {
                let (partner, sign) = word.rotated_by(axis);
                self.incoming.push((partner, sign * sine * *coefficient));
                *coefficient *= cosine;
            }
        }
        if self.incoming.is_empty() {
            return;
        }
        let needed = self.words.len() + self.incoming.len();
        if !self.indexed || self.slots.len() < 2 * needed {
            self.rebuild_index(needed);
        }
        let incoming = std::mem::take(&mut self.incoming);
        for &(word, coefficient) in &incoming {
            self.add(word, coefficient);
        }
        self.incoming = incoming;
    }

    fn add(&mut self, word: PauliWord, coefficient: f64) {
        let mask = self.slots.len() - 1;
        let mut slot = scramble(word) & mask;
        loop {
            match self.slots[slot] {
                VACANT => {
                    self.slots[slot] = self.words.len() as u32;
                    self.words.push(word);
                    self.coefficients.push(coefficient);
                    return;
                }
                found if self.words[found as usize] == word => {
                    self.coefficients[found as usize] += coefficient;
                    return;
                }
                _ => slot = (slot + 1) & mask,
            }
        }
    }

    fn rebuild_index(&mut self, capacity: usize) {
        let size = (2 * capacity.max(8)).next_power_of_two();
        self.slots.clear();
        self.slots.resize(size, VACANT);
        let mask = size - 1;
        for (index, &word) in self.words.iter().enumerate() {
            let mut slot = scramble(word) & mask;
            while self.slots[slot] != VACANT {
                slot = (slot + 1) & mask;
            }
            self.slots[slot] = index as u32;
        }
        self.indexed = true;
    }

    pub(crate) fn extract_below(
        &mut self,
        _permit: &DiscardPermit,
        cutoff: f64,
    ) -> Vec<(PauliWord, f64)> {
        let mut removed = Vec::new();
        let mut kept = 0;
        for index in 0..self.words.len() {
            let (word, coefficient) = (self.words[index], self.coefficients[index]);
            if coefficient.abs() < cutoff {
                removed.push((word, coefficient));
            } else {
                self.words[kept] = word;
                self.coefficients[kept] = coefficient;
                kept += 1;
            }
        }
        if !removed.is_empty() {
            self.words.truncate(kept);
            self.coefficients.truncate(kept);
            self.indexed = false;
        }
        removed
    }
}
