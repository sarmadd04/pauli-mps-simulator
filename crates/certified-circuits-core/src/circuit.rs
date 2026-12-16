use crate::error::{Error, Result, finite};
use crate::pauli::PauliWord;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "gate", rename_all = "snake_case")]
pub enum Op {
    Rotation { axis: PauliWord, angle: f64 },
    Cz { a: usize, b: usize },
    Cx { control: usize, target: usize },
    H { qubit: usize },
}

impl Op {
    pub fn support(self) -> u64 {
        match self {
            Self::Rotation { axis, .. } => axis.support(),
            Self::Cz { a, b } => (1 << a) | (1 << b),
            Self::Cx { control, target } => (1 << control) | (1 << target),
            Self::H { qubit } => 1 << qubit,
        }
    }

    pub fn is_entangling(self) -> bool {
        self.support().count_ones() == 2
    }

    fn validate(self, qubits: usize) -> Result<()> {
        let check = |qubit: usize| {
            if qubit < qubits {
                Ok(())
            } else {
                Err(Error::QubitOutOfRange { qubit, qubits })
            }
        };
        match self {
            Self::Rotation { axis, angle } => {
                finite(angle, "rotation angle")?;
                if !(1..=2).contains(&axis.weight()) {
                    return Err(Error::AxisWeight(axis.weight()));
                }
                check(63 - axis.support().leading_zeros() as usize)
            }
            Self::Cz {
                a: first,
                b: second,
            }
            | Self::Cx {
                control: first,
                target: second,
            } => {
                check(first)?;
                check(second)?;
                if first == second {
                    return Err(Error::RepeatedQubit);
                }
                Ok(())
            }
            Self::H { qubit } => check(qubit),
        }
    }
}

pub fn conjugate_clifford(op: Op, word: PauliWord) -> (PauliWord, bool) {
    let bit = |mask: u64, qubit: usize| (mask >> qubit) & 1;
    let PauliWord { x, z } = word;
    match op {
        Op::Cz { a, b } => {
            let flip = bit(x, a) & bit(x, b) & (bit(z, a) ^ bit(z, b));
            let moved = (bit(x, b) << a) | (bit(x, a) << b);
            (PauliWord::new(x, z ^ moved), flip == 1)
        }
        Op::Cx { control, target } => {
            let flip = bit(x, control) & bit(z, target) & (bit(x, target) ^ bit(z, control) ^ 1);
            let spread_x = bit(x, control) << target;
            let spread_z = bit(z, target) << control;
            (PauliWord::new(x ^ spread_x, z ^ spread_z), flip == 1)
        }
        Op::H { qubit } => {
            let swap = (bit(x, qubit) ^ bit(z, qubit)) << qubit;
            let flip = bit(x, qubit) & bit(z, qubit);
            (PauliWord::new(x ^ swap, z ^ swap), flip == 1)
        }
        Op::Rotation { .. } => (word, false),
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Circuit {
    qubits: usize,
    layers: Vec<Vec<Op>>,
}

impl Circuit {
    pub fn new(qubits: usize, layers: Vec<Vec<Op>>) -> Result<Self> {
        let circuit = Self { qubits, layers };
        circuit.validate()?;
        Ok(circuit)
    }

    pub fn validate(&self) -> Result<()> {
        if !(1..=64).contains(&self.qubits) {
            return Err(Error::QubitCount(self.qubits));
        }
        self.layers
            .iter()
            .flatten()
            .try_for_each(|op| op.validate(self.qubits))
    }

    pub fn qubits(&self) -> usize {
        self.qubits
    }

    pub fn layers(&self) -> &[Vec<Op>] {
        &self.layers
    }

    pub fn depth(&self) -> usize {
        self.layers.len()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Observable {
    terms: Vec<(PauliWord, f64)>,
}

impl Observable {
    pub fn new(terms: Vec<(PauliWord, f64)>) -> Result<Self> {
        if terms.is_empty() {
            return Err(Error::EmptyObservable);
        }
        for (_, coefficient) in &terms {
            finite(*coefficient, "observable coefficient")?;
        }
        Ok(Self { terms })
    }

    pub fn average_z(qubits: &[usize]) -> Result<Self> {
        let share = 1.0 / qubits.len() as f64;
        Self::new(
            qubits
                .iter()
                .map(|&qubit| (PauliWord::new(0, 1 << qubit), share))
                .collect(),
        )
    }

    pub fn terms(&self) -> &[(PauliWord, f64)] {
        &self.terms
    }
}
