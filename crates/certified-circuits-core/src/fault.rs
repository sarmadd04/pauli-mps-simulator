#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    SkipDiscardedTerm,
    RenormalizeAfterTruncation,
    MisplaceOrthogonalityCenter,
}

#[cfg(feature = "faults")]
mod selection {
    use super::Fault;
    use std::cell::Cell;

    thread_local! {
        static ACTIVE: Cell<Option<Fault>> = const { Cell::new(None) };
    }

    pub fn with_fault<T>(fault: Fault, run: impl FnOnce() -> T) -> T {
        ACTIVE.set(Some(fault));
        let result = run();
        ACTIVE.set(None);
        result
    }

    pub fn active(fault: Fault) -> bool {
        ACTIVE.get() == Some(fault)
    }
}

#[cfg(feature = "faults")]
pub use selection::{active, with_fault};

#[cfg(not(feature = "faults"))]
pub const fn active(_: Fault) -> bool {
    false
}
