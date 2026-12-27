//! Learning from a person's own pen strokes.

mod adam;
mod cell;
mod judge;
mod learn;
mod reader;
mod sample;
#[cfg(test)]
mod testing;
mod weights;
mod writer;

pub use judge::{Judgement, Verdict};
pub use learn::{LearnOptions, Learned, Report};
pub use sample::{Sample, Skip};

/// Why training, or a step of it, did not finish.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TrainError {
    /// [`Control::cancel`](crate::Control::cancel) was called.
    #[error("the training was cancelled")]
    Cancelled,
    /// Too few lines have a text that is right.
    #[error("found {found} good lines to learn from, at least {needed} are needed")]
    TooLittle {
        /// How many good lines there are.
        found: usize,
        /// How many it takes.
        needed: usize,
    },
    /// The model writes this hand no better than before.
    #[error("the model did not get better at this handwriting")]
    NoGain,
    /// The learned model writes, but too few of its letters can be read to
    /// measure them.
    #[error("the words the model writes in this handwriting cannot be read")]
    Unreadable,
}
