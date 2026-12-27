//! Learning from a person's own pen strokes.

#[cfg_attr(not(test), expect(dead_code, reason = "the training will use it"))]
mod adam;
mod cell;
mod judge;
#[cfg_attr(not(test), expect(dead_code, reason = "the training will use it"))]
mod reader;
mod sample;
#[cfg(test)]
mod testing;
#[cfg_attr(not(test), expect(dead_code, reason = "the training will use it"))]
mod weights;
#[cfg_attr(not(test), expect(dead_code, reason = "the training will use it"))]
mod writer;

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
