//! Durable file writes: unique temp file, fsync, rename, fsync of the folder.

use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::Error;
use crate::error::io_err;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Create the missing folders of `dir` below `base`, one level at a time, with an fsync of
/// each new folder's parent. `base` itself is never created: when it is gone, this fails with
/// `NotFound` and creates nothing.
pub(crate) fn create_dirs_below(base: &Path, dir: &Path) -> std::io::Result<()> {
    let rest = dir.strip_prefix(base).map_err(|_| {
        std::io::Error::other(format!("{} is not in {}", dir.display(), base.display()))
    })?;
    let mut cur = base.to_path_buf();
    for part in rest.components() {
        let parent = cur.clone();
        cur.push(part);
        match std::fs::create_dir(&cur) {
            Ok(()) => sync_dir(&parent)?,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && cur.is_dir() => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Flush a folder's entries (a created or renamed file) to disk. A no-op where a folder cannot be
/// opened for this (non-Unix).
pub(crate) fn fsync_dir(dir: &Path) -> Result<(), Error> {
    sync_dir(dir).map_err(io_err(dir))
}

fn sync_dir(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    std::fs::File::open(dir)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

/// `Some(true)` when the open `file` is the file at `path` (same device and inode), `None` when
/// `path` is gone. A lock taken on a file that was deleted or replaced meanwhile excludes
/// nobody; the lock functions check with this after the lock is held.
#[cfg(unix)]
pub(crate) fn is_same_file(file: &std::fs::File, path: &Path) -> std::io::Result<Option<bool>> {
    use std::os::unix::fs::MetadataExt;
    let open = file.metadata()?;
    match std::fs::metadata(path) {
        Ok(now) => Ok(Some(open.dev() == now.dev() && open.ino() == now.ino())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// As above, with the number of the file on its volume. Windows can give the number to another
/// file once a file is gone and closed, so both are open while they are compared.
#[cfg(windows)]
pub(crate) fn is_same_file(file: &std::fs::File, path: &Path) -> std::io::Result<Option<bool>> {
    use same_file::Handle;
    let open = Handle::from_file(file.try_clone()?)?;
    match Handle::from_path(path) {
        Ok(now) => Ok(Some(open == now)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Without an answer nothing is written.
#[cfg(not(any(unix, windows)))]
pub(crate) fn is_same_file(_file: &std::fs::File, _path: &Path) -> std::io::Result<Option<bool>> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// Rename `from` to `to`, then fsync the folder of `to` and, when it is another one, the folder
/// of `from`.
pub(crate) fn rename_durable(from: &Path, to: &Path) -> Result<(), Error> {
    std::fs::rename(from, to).map_err(io_err(to))?;
    let dir_of = |p: &Path| match p.parent() {
        Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
        _ => Path::new(".").to_path_buf(),
    };
    let (to_dir, from_dir) = (dir_of(to), dir_of(from));
    fsync_dir(&to_dir)?;
    if from_dir != to_dir {
        fsync_dir(&from_dir)?;
    }
    Ok(())
}

/// Write `bytes` to `path` atomically: a temp file `.<name>.<pid>.<counter>.tmp` in the same
/// folder (unique, so concurrent writers never share one), fsync, rename, fsync of the folder.
/// With `private` the file has mode 0600 from its creation on. The folder must exist: a write
/// into a folder that was removed (or renamed away) fails with `NotFound` and never brings it
/// back.
pub(crate) fn write_atomic_in(path: &Path, bytes: &[u8], private: bool) -> Result<(), Error> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let tmp = dir.join(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let write = || -> std::io::Result<()> {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        if private {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        #[cfg(unix)]
        if private {
            use std::os::unix::fs::PermissionsExt;
            f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    };
    let _ = private;
    write().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        io_err(path)(e)
    })?;
    fsync_dir(dir)
}

/// A link to a folder. On Windows a junction: it needs no rights.
#[cfg(test)]
pub(crate) fn link_dir(target: &Path, link: &Path) {
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link).unwrap();
    #[cfg(windows)]
    {
        let made = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .args([link, target])
            .output()
            .unwrap();
        assert!(made.status.success(), "{made:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_that_was_made_again_is_another_file() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("f");
        let write = || std::fs::write(&path, "").unwrap();
        write();
        let first = std::fs::File::open(&path).unwrap();
        assert_eq!(is_same_file(&first, &path).unwrap(), Some(true));
        // Another handle and other bytes do not make another file.
        std::fs::write(&path, "more").unwrap();
        assert_eq!(is_same_file(&first, &path).unwrap(), Some(true));
        std::fs::remove_file(&path).unwrap();
        assert_eq!(is_same_file(&first, &path).unwrap(), None);
        write();
        assert_eq!(is_same_file(&first, &path).unwrap(), Some(false));
    }

    #[test]
    fn create_dirs_below_creates_the_missing_levels_but_never_the_base() {
        let d = tempfile::tempdir().unwrap();
        let base = d.path().join("accounts/anna");
        let dir = base.join("digests/marks");
        let err = create_dirs_below(&base, &dir).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(!base.exists());
        std::fs::create_dir_all(&base).unwrap();
        create_dirs_below(&base, &dir).unwrap();
        assert!(dir.is_dir());
        create_dirs_below(&base, &dir).unwrap();
    }

    #[test]
    fn write_atomic_in_never_creates_its_folder() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("gone/f.json");
        assert!(write_atomic_in(&path, b"{}", false).is_err());
        assert!(!d.path().join("gone").exists());
    }
}
