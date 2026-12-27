//! Learning from a person's own pen strokes.

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "only the training that comes next uses it")
)]
mod sample;

pub use sample::{Sample, Skip};
