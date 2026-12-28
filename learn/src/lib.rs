//! Learns a person's handwriting for Gargot from the pen strokes of their written lines.
//!
//! [`Line`]s hold the strokes and the text of what a person wrote. [`pair`] puts the two
//! together. A `HandFolder` keeps the answers and the models of a hand in a private folder.
//! With the cargo feature `learn`, which is on by default, `look` judges the lines, `learn`
//! makes a model of the hand and `write` writes with it.
//!
//! ```no_run
//! # #[cfg(feature = "learn")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::path::Path;
//!
//! use gargot_learn::{BASE, Control, HandFolder, Line, learn};
//!
//! // The lines the person wrote, from your program. This one has a single stroke.
//! let lines = vec![Line::new("Hello there", vec![vec![[0.0, 0.0], [3.0, 5.0]]])];
//! let base = BASE.open(&std::fs::read(BASE.file_name)?)?;
//! let data = Path::new("data");
//! std::fs::create_dir_all(data)?;
//! let folder = HandFolder::at(data, "mine")?;
//! folder.claim()?;
//! let _lock = folder.lock()?;
//! let answers = folder.answers()?;
//! let (model, went) = learn(&base, &lines, &answers, 1, &Control::new())?;
//! folder.keep_model(&model.to_bytes())?;
//! println!("{} of {} test words can be read", went.readable, went.words);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "learn"))]
//! # fn main() {}
//! ```
//!
//! Call [`sweep`] when the program starts: it finishes a delete that a crash cut off. On Windows
//! the private folder has the rights of the data folder, so choose one that only this person can
//! open.
//!
//! Texts and strokes never get into an error or a `Debug` output, with two exceptions.
//! `Error::Write` names the characters of a typed text that cannot be written. `WrittenLine` is
//! from Gargot and shows its strokes with `{:?}`, so do not log it. A [`Look`] shows which
//! letters are rare, but no text and no strokes.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod answer;
#[cfg(feature = "learn")]
mod base;
mod error;
mod files;
mod folder;
mod ink;
#[cfg(feature = "learn")]
mod learn;
mod line;
#[cfg(feature = "learn")]
mod practice;
mod remove;

pub use answer::Answer;
#[cfg(feature = "learn")]
pub use base::{BASE, Base};
pub use error::Error;
pub use folder::{HandFolder, HandLock};
#[cfg(feature = "learn")]
pub use gargot::{Control, Model, WriteError, WrittenLine};
pub use ink::{Area, Pair, Stroke, ink_lines, pair};
#[cfg(feature = "learn")]
pub use learn::{ENOUGH, Went, learn, look, practice, threads, write};
pub use line::{Line, Look, line_id};
#[cfg(feature = "learn")]
pub use practice::known;
pub use remove::{remove, sweep};

/// The example of the README is checked with the other examples.
#[cfg(all(doctest, feature = "learn"))]
#[doc = include_str!("../README.md")]
struct Readme;
