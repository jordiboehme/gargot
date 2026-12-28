//! What can go wrong.

use std::borrow::Cow;
use std::io;
use std::path::{Path, PathBuf};

/// Errors of this crate. They never hold a text or strokes.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("{path}: {source}")]
    Io { path: PathBuf, source: io::Error },
    /// A file of the private folder that is no valid JSON or not of the expected shape. It stays
    /// as it is.
    #[error(
        "The file {} of the handwriting is damaged. Delete the handwriting data and start again.",
        file_name(path)
    )]
    Damaged { path: PathBuf },
    /// A file of the private folder with a version that is not known here. It stays as it is.
    #[error(
        "The file {} of the handwriting comes from a newer version of this program. Update the program to use it.",
        file_name(path)
    )]
    Version { path: PathBuf },
    #[error(
        "This name is not possible. Use 1 to 64 of a-z, 0-9, - and _, starting with a letter or digit."
    )]
    Name,
    #[error("There is no model before this one. Learn again to get one.")]
    NoModelBefore,
    #[error("A learning of this handwriting runs already. Wait until it is done or stop it.")]
    Learning,
    /// A link in place of `<data>/hand` or of the folder of a name. It is never followed.
    #[error("{path} is a link, not a folder. Nothing was changed. Remove the link and try again.")]
    Link { path: PathBuf },
    /// Only on Windows, which renames no folder that has an open file in it.
    #[error("Another program uses {path}. Nothing was changed. Try again.")]
    Busy { path: PathBuf },
    /// The folder that this process began with was deleted.
    #[error("The handwriting data was deleted meanwhile. Nothing was saved. Start again.")]
    Gone,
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
