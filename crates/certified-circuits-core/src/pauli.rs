use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Symbol {
    #[default]
    I,
    X,
    Y,
    Z,
}

impl Symbol {
    pub const fn bits(self) -> (bool, bool) {
        match self {
            Self::I => (false, false),
            Self::X => (true, false),
            Self::Y => (true, true),
            Self::Z => (false, true),
        }
    }

    const fn from_bits(x: bool, z: bool) -> Self {
        match (x, z) {
            (false, false) => Self::I,
            (true, false) => Self::X,
            (true, true) => Self::Y,
            (false, true) => Self::Z,
        }
    }
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct PauliWord {
    pub x: u64,
    pub z: u64,
}

impl PauliWord {
    pub const IDENTITY: Self = Self { x: 0, z: 0 };

    pub const fn new(x: u64, z: u64) -> Self {
        Self { x, z }
    }

    pub const fn single(qubit: usize, symbol: Symbol) -> Self {
        let (x, z) = symbol.bits();
        Self {
            x: (x as u64) << qubit,
            z: (z as u64) << qubit,
        }
    }

    pub fn parse(text: &str) -> Result<Self> {
        if text.is_empty() || text.len() > 64 {
            return Err(Error::PauliSyntax(text.to_owned()));
        }
        text.chars()
            .enumerate()
            .try_fold(Self::IDENTITY, |word, (qubit, letter)| {
                let symbol = match letter {
                    'I' => Symbol::I,
                    'X' => Symbol::X,
                    'Y' => Symbol::Y,
                    'Z' => Symbol::Z,
                    _ => return Err(Error::PauliSyntax(text.to_owned())),
                };
                let site = Self::single(qubit, symbol);
                Ok(Self::new(word.x | site.x, word.z | site.z))
            })
    }

    pub const fn support(self) -> u64 {
        self.x | self.z
    }

    pub const fn weight(self) -> u32 {
        self.support().count_ones()
    }

    pub const fn symbol(self, qubit: usize) -> Symbol {
        Symbol::from_bits((self.x >> qubit) & 1 == 1, (self.z >> qubit) & 1 == 1)
    }

    pub const fn commutes_with(self, other: Self) -> bool {
        ((self.x & other.z) ^ (self.z & other.x))
            .count_ones()
            .is_multiple_of(2)
    }

    pub const fn times(self, other: Self) -> (Self, u32) {
        let product = Self::new(self.x ^ other.x, self.z ^ other.z);
        let phase = (self.x & self.z).count_ones()
            + (other.x & other.z).count_ones()
            + 2 * (self.z & other.x).count_ones()
            + 3 * (product.x & product.z).count_ones();
        (product, phase % 4)
    }

    pub const fn rotated_by(self, axis: Self) -> (Self, f64) {
        let (partner, phase) = axis.times(self);
        (partner, if (phase + 1) % 4 == 0 { 1.0 } else { -1.0 })
    }

    pub fn display(self, qubits: usize) -> String {
        (0..qubits)
            .map(|qubit| self.symbol(qubit).to_string())
            .collect()
    }
}

impl fmt::Display for Symbol {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::I => "I",
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        })
    }
}
