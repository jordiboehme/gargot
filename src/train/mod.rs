//! Learning from a person's own pen strokes.

mod judge;
mod sample;

pub use judge::{Judgement, Verdict};
pub use sample::{Sample, Skip};

/// Why training, or a step of it, did not finish.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TrainError {
    /// [`Control::cancel`](crate::Control::cancel) was called.
    #[error("the training was cancelled")]
    Cancelled,
}
