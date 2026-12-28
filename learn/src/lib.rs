//! Learns a person's handwriting for Gargot from the pen strokes of their written lines.
//!
//! Texts and strokes never get into a log or a `Debug` output.

#![forbid(unsafe_code)]

mod answer;
mod error;
mod files;
mod folder;
mod ink;
mod line;
mod remove;

pub use answer::Answer;
pub use error::Error;
pub use folder::{HandFolder, HandLock};
pub use ink::{Area, Pair, Stroke, ink_lines, pair};
pub use line::{Line, Look, line_id};
pub use remove::{remove, sweep};
