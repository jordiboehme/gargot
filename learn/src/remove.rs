//! `<data>/hand/<name>`: its write lock and its removal.
//!
//! A symlink in place of `hand` or of `hand/<name>` is never followed: what it points to is
//! not ours. On Windows a junction counts as one too.

use std::fs::File;
use std::hash::{BuildHasher, RandomState};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use crate::Error;
use crate::error::io_err;
use crate::files::rename_durable;

/// `<data>/hand`: one folder for each name.
pub(crate) const HAND_DIR: &str = "hand";
/// `<data>/hand/.lock`: held for each change below `<data>/hand`, only for a moment.
pub(crate) const LOCK_FILE: &str = ".lock";
/// The name start of a folder that is being removed (`.removed-<name>-<16 hex digits>`).
const TOMBSTONE_PREFIX: &str = ".removed-";

/// The held write lock. It is free again when this is dropped or the process dies.
#[derive(Debug)]
#[must_use = "the lock is free again when this is dropped"]
pub(crate) struct WriteLock {
    _file: File,
}

/// Take the write lock of `<data>/hand`, which must be there. Waits for its turn.
pub(crate) fn write_lock(data: &Path) -> Result<WriteLock, Error> {
    let path = data.join(HAND_DIR).join(LOCK_FILE);
    let file = open_lock(&path)?;
    file.lock().map_err(io_err(&path))?;
    Ok(WriteLock { _file: file })
}

/// Opens a lock file and creates it when it is missing, only for its owner. Not its folder.
pub(crate) fn open_lock(path: &Path) -> Result<File, Error> {
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).truncate(false).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path).map_err(io_err(path))
}

/// Names are folder names: lowercase letters, digits, `-` and `_`, up to 64 characters.
pub(crate) fn check_name(name: &str) -> Result<(), Error> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_');
    if ok { Ok(()) } else { Err(Error::Name) }
}

/// Whether `name` has a folder. [`Error::Link`] for a symlink in place of
/// `<data>/hand` or of the folder. Links above are fine, the data folder can be kept elsewhere.
pub(crate) fn exists(data: &Path, name: &str) -> Result<bool, Error> {
    check_name(name)?;
    Ok(root_exists(data)? && is_there(&data.join(HAND_DIR).join(name))?.is_some())
}

/// A file with the name `hand` is not ours: then there is no handwriting.
fn root_exists(data: &Path) -> Result<bool, Error> {
    Ok(is_there(&data.join(HAND_DIR))?.is_some_and(|meta| meta.is_dir()))
}

fn is_there(path: &Path) -> Result<Option<std::fs::Metadata>, Error> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_symlink() => Err(Error::Link {
            path: path.to_path_buf(),
        }),
        Ok(meta) => Ok(Some(meta)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io_err(path)(e)),
    }
}

/// Remove `<data>/hand/<name>` with everything in it, also while a learning runs: that one
/// finds its folder gone and writes nothing. Creates nothing when there is nothing to remove.
/// Returns whether there was something.
///
/// Windows refuses this with [`Error::Busy`] while a file of the folder is open, by another
/// program or by a [`HandFolder`](crate::HandFolder) of this one. Then nothing was changed.
pub fn remove(data: &Path, name: &str) -> Result<bool, Error> {
    if !exists(data, name)? && !has_leftover(data, name)? {
        return Ok(false);
    }
    let lock = write_lock(data)?;
    remove_locked(data, name, &lock)
}

/// [`remove`] under the write lock of the same `data`. The folder is first renamed, so it is
/// gone as a whole. An error also when the renamed folder cannot be deleted: another call
/// tries it again, and so does [`sweep`].
pub(crate) fn remove_locked(data: &Path, name: &str, _lock: &WriteLock) -> Result<bool, Error> {
    let root = data.join(HAND_DIR);
    let there = exists(data, name)?;
    if there {
        // Its keys are random.
        let random = RandomState::new().hash_one(());
        let tombstone = format!("{TOMBSTONE_PREFIX}{name}-{random:016x}");
        let dir = root.join(name);
        rename_durable(&dir, &root.join(tombstone)).map_err(|e| match e {
            Error::Io { source, .. } if is_in_use(&source) => Error::Busy { path: dir },
            e => e,
        })?;
    }
    let left = tombstones(data, Some(name))?;
    // All of them are tried: one that is stuck must not keep the others.
    let mut first = None;
    for path in &left {
        if let Err(e) = delete(path) {
            first.get_or_insert(io_err(path)(e));
        }
    }
    match first {
        Some(e) => Err(e),
        None => Ok(there || !left.is_empty()),
    }
}

/// Whether Windows refused to rename a folder because it is in use. An open file in it gives
/// "access denied", as missing rights do: the two cannot be told apart. An open folder that
/// must not be deleted, like the current folder of a shell, gives a sharing violation.
fn is_in_use(e: &std::io::Error) -> bool {
    const ERROR_ACCESS_DENIED: i32 = 5;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    // Elsewhere these numbers are other errors.
    cfg!(windows)
        && matches!(
            e.raw_os_error(),
            Some(ERROR_ACCESS_DENIED | ERROR_SHARING_VIOLATION)
        )
}

/// Whether a removal of `name` was not finished.
pub(crate) fn has_leftover(data: &Path, name: &str) -> Result<bool, Error> {
    Ok(!tombstones(data, Some(name))?.is_empty())
}

/// Finish the removals that a crash or a failed delete left. Returns those that failed again.
/// It touches nothing else.
pub fn sweep(data: &Path) -> Vec<Error> {
    // Without a leftover not even the lock is taken.
    let found = match tombstones(data, None) {
        Ok(found) if found.is_empty() => return Vec::new(),
        // What is behind a link is not ours.
        Err(Error::Link { .. }) => return Vec::new(),
        Ok(found) => found,
        Err(e) => return vec![e],
    };
    let _lock = match write_lock(data) {
        Ok(lock) => lock,
        Err(e) => return vec![e],
    };
    let failed = |path: &PathBuf| delete(path).err().map(io_err(path));
    found.iter().filter_map(failed).collect()
}

/// The unfinished removals, of all names or only of `name`.
fn tombstones(data: &Path, name: Option<&str>) -> Result<Vec<PathBuf>, Error> {
    if !root_exists(data)? {
        return Ok(Vec::new());
    }
    let root = data.join(HAND_DIR);
    let mut found = Vec::new();
    for entry in std::fs::read_dir(&root).map_err(io_err(&root))? {
        let entry = entry.map_err(io_err(&root))?;
        let file_name = entry.file_name();
        if let Some(of) = file_name.to_str().and_then(tombstone_of)
            && name.is_none_or(|name| name == of)
        {
            found.push(entry.path());
        }
    }
    Ok(found)
}

/// The name that a tombstone is of, `None` for any other file.
fn tombstone_of(file_name: &str) -> Option<&str> {
    let (name, hex) = file_name.strip_prefix(TOMBSTONE_PREFIX)?.rsplit_once('-')?;
    let is_hex = hex.len() == 16 && hex.bytes().all(|b| b.is_ascii_hexdigit());
    (is_hex && check_name(name).is_ok()).then_some(name)
}

/// A folder or a file. Links in it are removed and never followed.
fn delete(path: &Path) -> std::io::Result<()> {
    let deleted = match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => std::fs::remove_dir_all(path),
        // A link to a folder. This removes only the link.
        #[cfg(windows)]
        Ok(meta) if std::os::windows::fs::FileTypeExt::is_symlink_dir(&meta.file_type()) => {
            std::fs::remove_dir(path)
        }
        Ok(_) => std::fs::remove_file(path),
        Err(e) => Err(e),
    };
    match deleted {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::link_dir;
    use std::fs;

    fn add(data: &Path, name: &str) -> PathBuf {
        let dir = data.join(HAND_DIR).join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("mine.fchw"), "model").unwrap();
        dir
    }

    #[test]
    fn only_a_tombstone_has_a_name() {
        let hex = "0123456789abcdef";
        assert_eq!(tombstone_of(&format!(".removed-a-{hex}")), Some("a"));
        assert_eq!(tombstone_of(&format!(".removed-a-b-{hex}")), Some("a-b"));
        for name in [
            "a",
            ".lock",
            ".removed-a",
            ".removed-a-0123",
            ".removed--0123456789abcdef",
            ".removed-a-0123456789abcdeg",
        ] {
            assert_eq!(tombstone_of(name), None, "{name}");
        }
    }

    #[test]
    fn nothing_to_remove_creates_nothing() {
        let data = tempfile::tempdir().unwrap();
        assert!(!remove(data.path(), "anna").unwrap());
        assert!(sweep(data.path()).is_empty());
        assert_eq!(fs::read_dir(data.path()).unwrap().count(), 0);
        // A file of that name is not ours.
        fs::write(data.path().join(HAND_DIR), "mine").unwrap();
        assert!(!remove(data.path(), "anna").unwrap());
        assert!(sweep(data.path()).is_empty());
        assert_eq!(fs::read(data.path().join(HAND_DIR)).unwrap(), b"mine");
    }

    #[test]
    fn a_name_never_leads_out_of_the_folder() {
        let data = tempfile::tempdir().unwrap();
        let kept = add(data.path(), "anna");
        let beside = data.path().join("beside");
        fs::create_dir(&beside).unwrap();
        for name in ["", ".", "..", "../beside", "anna/..", "/", ".lock"] {
            assert!(remove(data.path(), name).is_err(), "{name}");
        }
        assert!(kept.is_dir() && beside.is_dir());
    }

    #[test]
    fn an_unfinished_removal_is_finished_by_the_next() {
        let data = tempfile::tempdir().unwrap();
        let left = add(data.path(), ".removed-anna-0123456789abcdef");
        let other = add(data.path(), ".removed-anna-b-0123456789abcdef");
        assert!(has_leftover(data.path(), "anna").unwrap());
        assert!(remove(data.path(), "anna").unwrap());
        assert!(!left.exists() && other.exists());
        assert!(!has_leftover(data.path(), "anna").unwrap());
        assert!(!remove(data.path(), "anna").unwrap());
        assert!(sweep(data.path()).is_empty());
        assert!(!other.exists());
    }

    #[test]
    fn a_link_in_the_folder_is_removed_and_not_followed() {
        let data = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let kept = add(outside.path(), "kept");
        let dir = add(data.path(), "anna");
        link_dir(&kept, &dir.join("link"));
        assert!(remove(data.path(), "anna").unwrap());
        assert!(!dir.exists());
        assert!(kept.join("mine.fchw").is_file());
    }

    /// A link with the name of a leftover goes, what it points to stays.
    #[test]
    fn a_link_in_place_of_a_leftover_is_removed_and_not_followed() {
        let data = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let kept = add(outside.path(), "kept");
        add(data.path(), "anna");
        let left = data.path().join(HAND_DIR);
        let left = left.join(".removed-anna-0123456789abcdef");
        link_dir(&kept, &left);
        assert!(remove(data.path(), "anna").unwrap());
        assert!(!left.is_symlink());
        assert!(kept.join("mine.fchw").is_file());
    }

    /// A file that another program has open and does not let anybody delete. It is in the
    /// leftover of an earlier removal: in the folder itself it would stop the rename already.
    #[cfg(windows)]
    #[test]
    fn a_removal_that_cannot_be_finished_is_an_error_until_it_is() {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        let data = tempfile::tempdir().unwrap();
        let left = add(data.path(), ".removed-anna-0123456789abcdef");
        let open = fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(left.join("mine.fchw"))
            .unwrap();
        add(data.path(), "anna");
        assert!(matches!(
            remove(data.path(), "anna"),
            Err(Error::Io { path, .. }) if path == left
        ));
        // Its name is free at once.
        assert!(!exists(data.path(), "anna").unwrap());
        assert!(remove(data.path(), "anna").is_err());
        assert_eq!(sweep(data.path()).len(), 1);
        assert!(left.is_dir());
        drop(open);
        assert!(remove(data.path(), "anna").unwrap());
        assert!(!has_leftover(data.path(), "anna").unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn a_removal_that_cannot_be_finished_is_an_error_until_it_is() {
        use std::os::unix::fs::PermissionsExt;
        let data = tempfile::tempdir().unwrap();
        let locked = add(data.path(), "anna").join("sub");
        fs::create_dir(&locked).unwrap();
        fs::write(locked.join("file"), "").unwrap();
        let mode = |path: &Path, mode| {
            fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
        };
        mode(&locked, 0o555);
        if fs::write(locked.join("probe"), "").is_ok() {
            eprintln!("skipped: running as root, a read-only folder can be written");
            return;
        }
        assert!(remove(data.path(), "anna").is_err());
        // Its name is free at once.
        assert!(!exists(data.path(), "anna").unwrap());
        assert!(remove(data.path(), "anna").is_err());
        assert_eq!(sweep(data.path()).len(), 1);
        let left = tombstones(data.path(), Some("anna")).unwrap();
        mode(&left[0].join("sub"), 0o755);
        assert!(remove(data.path(), "anna").unwrap());
        assert!(!has_leftover(data.path(), "anna").unwrap());
    }

    /// The order of the leftovers is by chance, so it is tried more than once.
    fn assert_only_the_stuck_one_is_left(data: &Path, stuck: &Path) {
        for _ in 0..8 {
            add(data, "anna");
            assert!(matches!(
                remove(data, "anna"),
                Err(Error::Io { path, .. }) if path == stuck
            ));
            assert_eq!(tombstones(data, Some("anna")).unwrap(), [stuck]);
            assert!(!exists(data, "anna").unwrap());
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_stuck_leftover_does_not_keep_the_new_removal() {
        use std::os::unix::fs::PermissionsExt;
        let data = tempfile::tempdir().unwrap();
        let stuck = add(data.path(), ".removed-anna-0123456789abcdef");
        let mode = |mode| fs::set_permissions(&stuck, fs::Permissions::from_mode(mode)).unwrap();
        mode(0o555);
        if fs::write(stuck.join("probe"), "").is_ok() {
            eprintln!("skipped: running as root, a read-only folder can be written");
            return;
        }
        assert_only_the_stuck_one_is_left(data.path(), &stuck);
        mode(0o755);
    }

    #[cfg(windows)]
    #[test]
    fn a_stuck_leftover_does_not_keep_the_new_removal() {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        let data = tempfile::tempdir().unwrap();
        let stuck = add(data.path(), ".removed-anna-0123456789abcdef");
        let _open = fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(stuck.join("mine.fchw"))
            .unwrap();
        assert_only_the_stuck_one_is_left(data.path(), &stuck);
    }

    #[test]
    fn a_name_has_1_to_64_of_the_allowed_characters() {
        let long = "a".repeat(64);
        for name in ["a", "0", "anna-b_2", &long] {
            assert!(check_name(name).is_ok(), "{name}");
        }
        let too_long = "a".repeat(65);
        for name in ["", "-a", "_a", "Anna", "a b", "a.b", "a/b", "ä", &too_long] {
            assert!(matches!(check_name(name), Err(Error::Name)), "{name}");
        }
    }
}
