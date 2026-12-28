//! What can go wrong.

use std::borrow::Cow;
use std::io;
use std::path::{Path, PathBuf};

/// Errors of this crate. They never hold a text or strokes. Only `Error::Write` names
/// characters: those of a typed text that cannot be written.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A file or folder could not be read or written.
    #[error("{path}: {source}")]
    Io {
        /// The file or folder.
        path: PathBuf,
        /// What the system said.
        source: io::Error,
    },
    /// A file of the private folder that is no valid JSON or not of the expected shape. It stays
    /// as it is.
    #[error(
        "The file {} of the handwriting is damaged. Delete the handwriting data and start again.",
        file_name(path)
    )]
    Damaged {
        /// The file.
        path: PathBuf,
    },
    /// A file of the private folder with a version that is not known here. It stays as it is.
    #[error(
        "The file {} of the handwriting comes from a newer version of this program. Update the program to use it.",
        file_name(path)
    )]
    Version {
        /// The file.
        path: PathBuf,
    },
    /// The name of a hand is not one that [`HandFolder::at`](crate::HandFolder::at) takes.
    #[error(
        "This name is not possible. Use 1 to 64 of a-z, 0-9, - and _, starting with a letter or digit."
    )]
    Name,
    /// There is no model to go back to.
    #[error("There is no model before this one. Learn again to get one.")]
    NoModelBefore,
    /// Another learning of this hand holds the lock.
    #[error("A learning of this handwriting runs already. Wait until it is done or stop it.")]
    Learning,
    /// A link in place of `<data>/hand` or of the folder of a name. It is never followed.
    #[error("{path} is a link, not a folder. Nothing was changed. Remove the link and try again.")]
    Link {
        /// Where the link is.
        path: PathBuf,
    },
    /// Only on Windows, which renames no folder that has an open file in it.
    #[error("Another program uses {path}. Nothing was changed. Try again.")]
    Busy {
        /// The folder of the hand.
        path: PathBuf,
    },
    /// The folder that this process began with was deleted.
    #[error("The handwriting data was deleted meanwhile. Nothing was changed. Start again.")]
    Gone,
    /// The bytes of the base model have another size, SHA-256 or content than the pinned file.
    #[cfg(feature = "learn")]
    #[error("The base model is damaged. Download it again.")]
    BaseDamaged,
    /// Too few good lines to learn from.
    #[cfg(feature = "learn")]
    #[error("{good} good lines are there, {} are needed.", crate::ENOUGH)]
    TooFew {
        /// How many good lines there are.
        good: usize,
    },
    /// The work was cancelled.
    #[cfg(feature = "learn")]
    #[error("It was stopped. You can start it again at any time.")]
    Stopped,
    /// The learned model was not better than the base model.
    #[cfg(feature = "learn")]
    #[error(
        "The new model is no better at this hand than the base model. Add more lines and learn again."
    )]
    NoGain,
    /// The words of the learned model cannot be read.
    #[cfg(feature = "learn")]
    #[error(
        "The words of the new model cannot be read. Check the lines it asks about, add more lines and learn again."
    )]
    Unreadable,
    /// The learned model has impossible numbers, or a cause that this library does not know.
    #[cfg(feature = "learn")]
    #[error("The learning failed and gave no model. Learn again.")]
    LearnFailed,
    /// A typed text that cannot be written. It names the characters that are not possible, so
    /// do not log it when the texts are private.
    #[cfg(feature = "learn")]
    #[error("{0} - change the text and try again")]
    Write(gargot::WriteError),
}

/// Without the message of Gargot: the texts here say what to do next.
#[cfg(feature = "learn")]
impl From<gargot::train::TrainError> for Error {
    fn from(e: gargot::train::TrainError) -> Error {
        use gargot::train::TrainError;
        match e {
            TrainError::Cancelled => Error::Stopped,
            TrainError::TooLittle { found, .. } => Error::TooFew { good: found },
            TrainError::NoGain => Error::NoGain,
            TrainError::Unreadable => Error::Unreadable,
            _ => Error::LearnFailed,
        }
    }
}

fn file_name(path: &Path) -> Cow<'_, str> {
    path.file_name().unwrap_or_default().to_string_lossy()
}

pub(crate) fn io_err(path: &Path) -> impl FnOnce(io::Error) -> Error + '_ {
    move |source| Error::Io {
        path: path.to_path_buf(),
        source,
    }
}
