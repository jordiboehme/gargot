//! Handwriting: turns a line of text into pen strokes, as a person would
//! write it.
//!
//! A small neural network writes the letters (Alex Graves, "Generating
//! Sequences With Recurrent Neural Networks", 2013), a second one reads
//! every try back and the best try is taken. Accents and signs the network
//! does not know are added by Gargot.
//!
//! [`Model::write`] does the work. The model is a file of about 15 MB
//! that is not in this crate: take it from the
//! [releases](https://github.com/jordiboehme/gargot/releases) and check its
//! SHA-256. The model has other terms than the code: it comes from
//! [Ductus](https://github.com/milar111/Ductus) by Daniel Yordanov (MIT) and
//! learned from the IAM On-Line Handwriting Database, which is free for
//! non-commercial research. The
//! [README](https://github.com/jordiboehme/gargot#may-i-use-the-model) says more.
//!
//! A model you trained with Ductus works too: [`Model::with_writer`] and
//! [`Model::measured`].
//!
//! # Training
//!
//! With the cargo feature `train`, which is off by default, a model learns the
//! handwriting of a person: `Model::learn`.
//!
//! - In go a model to start from and lines the person wrote, each a
//!   `train::Sample`: its text and its pen strokes. At least 50 good lines are
//!   needed, and more are better. `train::practice` gives sentences to copy.
//! - Out comes a new model that writes in that hand, and a report: how many
//!   lines were used, which samples were left out and why, and how many test
//!   words can be read. The old model stays as it is.
//!
//! It takes minutes on a fast computer, and can take hours on an old one or
//! with one thread. For 1000 lines it needs about 1 to 1.5 GB of memory.
//! Everything stays on the computer: this crate sends nothing anywhere. The
//! message of `train::Skip::UnknownLetters` shows letters of a text, so do not
//! log it when the texts are private.
//!
//! Two things to know before:
//!
//! - The new model keeps the terms of the model it started from. For the one in
//!   the releases these are the terms above.
//! - The new model can imitate the handwriting of a person. Only train with the
//!   consent of that person.

#![deny(unsafe_code)]
#![warn(missing_docs)]

mod capitals;
mod checkpoint;
mod control;
#[allow(unsafe_code)]
mod kernel;
mod letters;
mod line;
mod marks;
mod measure;
mod model;
mod net;
mod phrase;
mod pickle;
mod reader;
mod rounds;
mod signs;
#[cfg(test)]
mod testing;
#[cfg(feature = "tools")]
#[doc(hidden)]
#[allow(missing_docs)]
pub mod tools;
#[cfg(feature = "train")]
pub mod train;
mod writer;

pub use control::Control;
pub use letters::unsupported;
pub use line::{MAX_LINE_CHARS, Options, WriteError, WrittenLine, line_length};
pub use measure::{MeasureError, Readable};
pub use model::{Model, ModelError};
