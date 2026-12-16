use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum Error {
    #[error("{0} qubits requested, but between 1 and 64 are supported")]
    QubitCount(usize),
    #[error("operation touches qubit {qubit}, but the circuit has {qubits}")]
    QubitOutOfRange { qubit: usize, qubits: usize },
    #[error("a two-qubit gate needs two different qubits")]
    RepeatedQubit,
    #[error("rotation axes must act on one or two qubits, not {0}")]
    AxisWeight(u32),
    #[error("cannot read the Pauli string {0:?}")]
    PauliSyntax(String),
    #[error("{0} is not finite")]
    NotFinite(&'static str),
    #[error("initial state is malformed: {0}")]
    InitialState(&'static str),
    #[error("singular value decomposition did not converge")]
    Decomposition,
    #[error("the observable has no terms")]
    EmptyObservable,
    #[error("stored certificate does not add up: {0}")]
    Verification(&'static str),
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn finite(value: f64, name: &'static str) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::NotFinite(name))
    }
}
