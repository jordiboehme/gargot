//! What a hand keeps on disk for one name: `<data>/hand/<name>`.
//!
//! This is very private data: a model can imitate a handwriting. The folders have mode 0700 and
//! the files 0600. Texts and strokes never get into an error or a `Debug` output.
//!
//! Two processes can work on the folder at the same time and each can be killed at any moment.
//! Every file changes with a rename, so a reader needs no lock and sees the old or the new
//! file. Every change holds the write lock `<data>/hand/.lock` for a moment. It is outside of
//! the folders of the names, so that [`HandFolder::delete`] never removes a lock that another
//! process waits for.
//!
//! The folder can be removed at any time, also by another process, and the next person can have
//! the same name. So the first write of a [`HandFolder`], or
//! [`HandFolder::claim`], keeps the lock file of the folder open. Each later write checks under
//! the write lock that the folder still has this very file, else it is [`Error::Gone`]. A delete
//! checks the same. A read has no lock, so it checks after it: a folder never gets its name back,
//! so what was read before is from the right one.
//!
//! Windows renames no folder that has an open file in it, and a removal starts with a rename. So
//! there a removal is [`Error::Busy`] while another [`HandFolder`] has written, or while anybody
//! reads a file of the folder. A [`HandFolder`] and its clones never stand in their own way:
//! [`HandFolder::delete`] closes their lock file and waits for their reads.

use std::collections::BTreeMap;
use std::fs::{File, TryLockError};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::error::io_err;
use crate::files::{create_dirs_below, is_same_file, rename_durable, write_atomic_in};
use crate::remove::{self, HAND_DIR, LOCK_FILE as LOCK, WriteLock, open_lock};
use crate::{Answer, Error};

const ANSWERS: &str = "answers.json";
const LOOK: &str = "look.json";
const MINE: &str = "mine.fchw";
const BEFORE: &str = "before.fchw";
/// A new model before it gets the name [`MINE`].
const NEW: &str = ".new.fchw";
/// The model in use while [`HandFolder::swap_models`] works.
const ASIDE: &str = ".aside.fchw";
const VERSION: u32 = 1;

/// Read before the rest of a file: another version can have another shape.
#[derive(Deserialize)]
struct Head {
    version: u32,
}

#[derive(Serialize, Deserialize)]
struct AnswersFile {
    version: u32,
    answers: BTreeMap<String, Answer>,
}

#[derive(Serialize, Deserialize)]
struct LookFile {
    version: u32,
    look: serde_json::Value,
}

/// The private folder of one name. A clone writes into the same folder as the first.
///
/// It can be removed by another program, and somebody can make the next one with the same name.
/// After a [`claim`](Self::claim), a write or a [`delete`](Self::delete) this one never touches
/// the next: reads, writes and deletes are [`Error::Gone`]. Before that it reads and deletes the
/// folder that has the name now.
#[derive(Debug, Clone)]
pub struct HandFolder {
    data: PathBuf,
    name: String,
    /// `<data>/hand`
    root: PathBuf,
    /// `<data>/hand/<name>`
    dir: PathBuf,
    /// Shared by all clones. Who reads a file without the write lock holds this for reading, so
    /// that `delete` finds no file open. Who needs both takes the write lock first.
    claim: Arc<RwLock<Claim>>,
}

/// The folder that a [`HandFolder`] and its clones write into.
#[derive(Debug, Default)]
enum Claim {
    /// No write yet: the next one takes the folder that is there then.
    #[default]
    Nothing,
    /// The lock file of the folder that the first write found or made.
    Open(File),
    /// The folder was deleted from here. Nothing is written any more.
    Gone,
}

/// Held by the one learning of a name. It is free again when this is dropped or the
/// process dies.
#[derive(Debug)]
#[must_use = "the lock is free again when this is dropped"]
pub struct HandLock {
    _file: File,
}

impl HandFolder {
    /// The folder of `name`: 1 to 64 of a-z, 0-9, `-` and `_`, starting with a letter or digit.
    /// Creates nothing: without a folder there are no answers, no look and no model.
    pub fn at(data: &Path, name: &str) -> Result<HandFolder, Error> {
        remove::check_name(name)?;
        let root = data.join(HAND_DIR);
        Ok(HandFolder {
            data: data.to_path_buf(),
            name: name.to_string(),
            dir: root.join(name),
            root,
            claim: Arc::default(),
        })
    }

    /// From now on this writes only into the folder that is there now; a missing one is made.
    /// Call it before anything is read that a later write depends on.
    pub fn claim(&self) -> Result<(), Error> {
        self.start_write().map(drop)
    }

    /// The answers by line id.
    pub fn answers(&self) -> Result<BTreeMap<String, Answer>, Error> {
        let file: Option<AnswersFile> = self.read_json(ANSWERS)?;
        Ok(file.map(|f| f.answers).unwrap_or_default())
    }

    /// Keep the answer for the line `id`. `None` takes it back.
    pub fn answer(&self, id: &str, answer: Option<Answer>) -> Result<(), Error> {
        let _lock = self.start_write()?;
        let mut answers = self.answers()?;
        match answer {
            Some(answer) => {
                answers.insert(id.to_string(), answer);
            }
            None => {
                if answers.remove(id).is_none() {
                    return Ok(());
                }
            }
        }
        self.write_json(
            ANSWERS,
            &AnswersFile {
                version: VERSION,
                answers,
            },
        )
    }

    /// Replace the look. A file of a newer version is refused and stays as it is. A damaged one
    /// is replaced: it is only the result of the last look and can be made again.
    pub fn save_look(&self, look: &serde_json::Value) -> Result<(), Error> {
        let _lock = self.start_write()?;
        match self.look() {
            Ok(_) | Err(Error::Damaged { .. }) => {}
            Err(e) => return Err(e),
        }
        self.write_json(
            LOOK,
            &LookFile {
                version: VERSION,
                look: look.clone(),
            },
        )
    }

    /// The look that was saved last.
    pub fn look(&self) -> Result<Option<serde_json::Value>, Error> {
        let file: Option<LookFile> = self.read_json(LOOK)?;
        Ok(file.map(|f| f.look))
    }

    /// The model in use.
    pub fn model(&self) -> Result<Option<Vec<u8>>, Error> {
        self.read(MINE)
    }

    /// Whether there is a [`model`](Self::model), without reading it. Not when it is the one of
    /// somebody else.
    pub fn has_model(&self) -> bool {
        let found = self.read_own(|| Ok(self.path(MINE).is_file()));
        matches!(found, Ok(Some(true)))
    }

    /// Use a new model. The old one becomes the one before.
    pub fn keep_model(&self, bytes: &[u8]) -> Result<(), Error> {
        let _lock = self.start_write()?;
        // The new model is complete on disk before anything else changes. The old one is
        // copied, not moved: there is a model in use at every moment.
        self.write(NEW, bytes)?;
        if let Some(old) = self.model()? {
            self.write(BEFORE, &old)?;
        }
        self.rename(NEW, MINE)
    }

    /// Use the model before again. The one in use becomes the one before.
    pub fn swap_models(&self) -> Result<(), Error> {
        let _lock = self.start_write()?;
        let Some(mine) = self.model()? else {
            return Err(Error::NoModelBefore);
        };
        if !self.has_before() {
            return Err(Error::NoModelBefore);
        }
        self.write(ASIDE, &mine)?;
        self.rename(BEFORE, MINE)?;
        // After a kill here `clean` does the last step.
        self.rename(ASIDE, BEFORE)
    }

    /// Whether [`swap_models`](Self::swap_models) has a model to go back to.
    pub fn has_before(&self) -> bool {
        // The second file is a swap that was killed before its last step.
        let found = self.read_own(|| Ok(self.path(BEFORE).is_file() || self.path(ASIDE).is_file()));
        matches!(found, Ok(Some(true)))
    }

    /// Take the lock for a learning. Fails at once when another learning of this name has it.
    pub fn lock(&self) -> Result<HandLock, Error> {
        // The write lock keeps `delete` away until the learning lock is held.
        let _lock = self.start_write()?;
        self.try_learning_lock()
    }

    /// Whether there is anything that [`delete`](Self::delete) removes, also a damaged file and
    /// what a failed delete left. Creates nothing.
    pub fn has_stored(&self) -> Result<bool, Error> {
        self.is_own_there(&self.claim_read())?;
        if remove::has_leftover(&self.data, &self.name)? {
            return Ok(true);
        }
        let found = self.read_own(|| {
            let files = match std::fs::read_dir(&self.dir) {
                // Deleted meanwhile.
                Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
                files => files.map_err(io_err(&self.dir))?,
            };
            for file in files {
                if file.map_err(io_err(&self.dir))?.file_name() != LOCK {
                    return Ok(true);
                }
            }
            Ok(false)
        })?;
        Ok(found == Some(true))
    }

    /// Whether a learning of this name runs now. Creates nothing.
    pub fn is_learning(&self) -> Result<bool, Error> {
        if !self.is_own_there(&self.claim_read())? {
            return Ok(false);
        }
        // `lock` holds the write lock while it takes the learning lock. So this probe never
        // stands in its way.
        let path = self.root.join(LOCK);
        let Some(write) = open_existing(&path)? else {
            return Ok(false);
        };
        write.lock_shared().map_err(io_err(&path))?;
        // Nobody replaces the folder from here on.
        if !self.is_own_there(&self.claim_read())? {
            return Ok(false);
        }
        let path = self.path(LOCK);
        let Some(learning) = open_existing(&path)? else {
            return Ok(false);
        };
        match learning.try_lock_shared() {
            Ok(()) => Ok(false),
            Err(TryLockError::WouldBlock) => Ok(true),
            Err(TryLockError::Error(e)) => Err(io_err(&path)(e)),
        }
    }

    /// Remove the folder of this name with everything in it. Refused while a learning runs, and
    /// on Windows with [`Error::Busy`] while another program or another [`HandFolder`] uses the
    /// folder; then nothing was changed and this one works on. After a delete this one and its
    /// clones write nothing any more: each write is [`Error::Gone`]. This is so too when there was
    /// nothing to remove, and when the lock file cannot be opened again after a refused delete:
    /// then it is not sure whose folder it is. Then only a new [`HandFolder`] can use it.
    ///
    /// [`Error::Gone`], and nothing is changed, when this one had a folder and another one has the
    /// name now: that is the folder of somebody else.
    pub fn delete(&self) -> Result<(), Error> {
        self.delete_with(|lock| remove::remove_locked(&self.data, &self.name, lock))
    }

    fn delete_with(
        &self,
        remove: impl FnOnce(&WriteLock) -> Result<bool, Error>,
    ) -> Result<(), Error> {
        {
            // Held for both, so that no clone makes the folder in between.
            let mut claim = self.claim_write();
            if !self.exists()? && !remove::has_leftover(&self.data, &self.name)? {
                *claim = Claim::Gone;
                return Ok(());
            }
        }
        let lock = self.write_lock()?;
        let mut claim = self.claim_write();
        // Nobody replaces the folder while the write lock is held.
        let was_there = self.is_own_there(&claim)?;
        if was_there {
            // No learning can start after this check: it needs the write lock.
            drop(self.try_learning_lock()?);
        }
        // Windows renames no folder with an open file in it, so the own lock file is closed.
        let path = self.path(LOCK);
        let closed = was_there && matches!(*claim, Claim::Open(_));
        if closed {
            *claim = Claim::Gone;
        }
        let removed = remove(&lock);
        if removed.is_ok() || (was_there && !matches!(self.exists(), Ok(true))) {
            *claim = Claim::Gone;
        } else if closed && let Ok(Some(file)) = open_existing(&path) {
            // Still the same file: only who holds the write lock removes the folder.
            *claim = Claim::Open(file);
        }
        removed.map(drop)
    }

    fn claim_read(&self) -> RwLockReadGuard<'_, Claim> {
        // After a panic it holds what it should: no change of it is done by halves.
        self.claim.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn claim_write(&self) -> RwLockWriteGuard<'_, Claim> {
        self.claim.write().unwrap_or_else(PoisonError::into_inner)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    /// Whether the name has a folder. A symlink in place of `<data>/hand` or of the folder of
    /// the name is an error: what it points to is not ours. Links above are fine, the data folder
    /// can be kept elsewhere.
    fn exists(&self) -> Result<bool, Error> {
        remove::exists(&self.data, &self.name)
    }

    /// Whether the name has a folder that this one may use: any before the first write, then only
    /// the one of the claim. [`Error::Gone`] for the folder of somebody else.
    fn is_own_there(&self, claim: &Claim) -> Result<bool, Error> {
        if !self.exists()? {
            return Ok(false);
        }
        match claim {
            Claim::Nothing => return Ok(true),
            Claim::Open(file) => {
                let path = self.path(LOCK);
                if is_same_file(file, &path).map_err(io_err(&path))? == Some(true) {
                    return Ok(true);
                }
            }
            Claim::Gone => {}
        }
        // It can have been removed since the first look, with nobody after it.
        if self.exists()? {
            Err(Error::Gone)
        } else {
            Ok(false)
        }
    }

    /// What `read` finds in the own folder, `None` without a folder. `read` must not take the
    /// claim: it is held meanwhile.
    fn read_own<T>(&self, read: impl FnOnce() -> Result<T, Error>) -> Result<Option<T>, Error> {
        let claim = self.claim_read();
        if !self.is_own_there(&claim)? {
            return Ok(None);
        }
        let found = read();
        // The folder can have been replaced before the read. When it is still the own one now,
        // it was so all the time.
        if matches!(*claim, Claim::Open(_)) && !self.is_own_there(&claim)? {
            return Ok(None);
        }
        found.map(Some)
    }

    /// Before every change: the write lock, the private folder, no leftovers. [`Error::Gone`]
    /// when the folder is not the claimed one any more; then nothing is created.
    fn start_write(&self) -> Result<WriteLock, Error> {
        {
            let claim = self.claim_read();
            let there = self.exists()?;
            if matches!(*claim, Claim::Gone) || (!there && matches!(*claim, Claim::Open(_))) {
                return Err(Error::Gone);
            }
        }
        let lock = self.write_lock()?;
        self.exists()?;
        let path = self.path(LOCK);
        {
            let mut claim = self.claim_write();
            match &*claim {
                Claim::Open(file) => match is_same_file(file, &path).map_err(io_err(&path))? {
                    Some(true) => self.private_dir(&self.dir)?,
                    _ => return Err(Error::Gone),
                },
                Claim::Nothing => {
                    self.private_dir(&self.dir)?;
                    *claim = Claim::Open(open_lock(&path)?);
                }
                Claim::Gone => return Err(Error::Gone),
            }
        }
        self.clean()?;
        Ok(lock)
    }

    /// Waits for its turn. The other side holds it only for one change.
    fn write_lock(&self) -> Result<WriteLock, Error> {
        self.private_dir(&self.root)?;
        remove::write_lock(&self.data)
    }

    fn try_learning_lock(&self) -> Result<HandLock, Error> {
        let path = self.path(LOCK);
        let file = open_lock(&path)?;
        match file.try_lock() {
            Ok(()) => Ok(HandLock { _file: file }),
            Err(TryLockError::WouldBlock) => Err(Error::Learning),
            Err(TryLockError::Error(e)) => Err(io_err(&path)(e)),
        }
    }

    /// Create `dir` when it is missing (never the data folder itself) and close it for others.
    fn private_dir(&self, dir: &Path) -> Result<(), Error> {
        create_dirs_below(&self.data, dir).map_err(io_err(dir))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
                .map_err(io_err(dir))?;
        }
        Ok(())
    }

    /// Clear up after a killed run. The caller holds the write lock, so no temp file is in use.
    fn clean(&self) -> Result<(), Error> {
        // Only a swap that was killed before its last step leaves no model before.
        if self.path(ASIDE).is_file() && !self.path(BEFORE).exists() {
            self.rename(ASIDE, BEFORE)?;
        }
        for entry in std::fs::read_dir(&self.dir).map_err(io_err(&self.dir))? {
            let entry = entry.map_err(io_err(&self.dir))?;
            if entry.file_name().to_str().is_some_and(is_temp) {
                let path = entry.path();
                std::fs::remove_file(&path).map_err(io_err(&path))?;
            }
        }
        Ok(())
    }

    fn read(&self, name: &str) -> Result<Option<Vec<u8>>, Error> {
        let path = self.path(name);
        let found = self.read_own(|| match std::fs::read(&path) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(e) => Err(io_err(&path)(e)),
        });
        found.map(Option::flatten)
    }

    fn read_json<T: DeserializeOwned>(&self, name: &str) -> Result<Option<T>, Error> {
        let Some(bytes) = self.read(name)? else {
            return Ok(None);
        };
        // The messages of serde are dropped: they can quote the file.
        let damaged = |_| Error::Damaged {
            path: self.path(name),
        };
        let head: Head = serde_json::from_slice(&bytes).map_err(damaged)?;
        if head.version != VERSION {
            return Err(Error::Version {
                path: self.path(name),
            });
        }
        serde_json::from_slice(&bytes).map(Some).map_err(damaged)
    }

    fn write_json<T: Serialize>(&self, name: &str, value: &T) -> Result<(), Error> {
        let bytes = serde_json::to_vec(value).expect("plain structs serialize");
        self.write(name, &bytes)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> Result<(), Error> {
        let path = self.path(name);
        write_atomic_in(&path, bytes, true)
    }

    fn rename(&self, from: &str, to: &str) -> Result<(), Error> {
        let to = self.path(to);
        rename_durable(&self.path(from), &to)
    }
}

/// Whether `name` is a temp file of this module: [`NEW`], [`ASIDE`], or
/// `.<name>.<pid>.<counter>.tmp` of `write_atomic_in` for a file that is written here.
fn is_temp(name: &str) -> bool {
    let number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    name == NEW
        || name == ASIDE
        || [ANSWERS, LOOK, BEFORE, NEW, ASIDE].iter().any(|file| {
            name.strip_prefix('.')
                .and_then(|n| n.strip_prefix(file))
                .and_then(|n| n.strip_prefix('.'))
                .and_then(|n| n.strip_suffix(".tmp"))
                .and_then(|n| n.split_once('.'))
                .is_some_and(|(pid, counter)| number(pid) && number(counter))
        })
}

/// A lock file to read, `None` when there is none.
fn open_existing(path: &Path) -> Result<Option<File>, Error> {
    match File::open(path) {
        Ok(file) => Ok(Some(file)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io_err(path)(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Look;
    use crate::files::link_dir;
    use serde_json::json;
    use std::fs;

    const SECRET: &str = "purple walrus";

    fn setup() -> (tempfile::TempDir, HandFolder) {
        let data = tempfile::tempdir().unwrap();
        let hand = HandFolder::at(data.path(), "anna").unwrap();
        (data, hand)
    }

    fn text(s: &str) -> Option<Answer> {
        Some(Answer::Text(s.into()))
    }

    fn names(hand: &HandFolder) -> Vec<String> {
        let mut names: Vec<_> = fs::read_dir(&hand.dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    fn before(hand: &HandFolder) -> Option<Vec<u8>> {
        hand.read(BEFORE).unwrap()
    }

    #[cfg(unix)]
    fn mode(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    /// Windows has no file modes.
    #[cfg(not(unix))]
    fn mode(_path: &Path) -> u32 {
        0
    }

    #[cfg(unix)]
    fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    #[cfg(not(unix))]
    fn set_mode(_path: &Path, _mode: u32) {}

    #[test]
    fn an_account_without_a_folder_is_empty_and_reading_creates_nothing() {
        let (data, hand) = setup();
        assert!(hand.answers().unwrap().is_empty());
        assert!(hand.look().unwrap().is_none());
        assert!(hand.model().unwrap().is_none());
        assert!(!hand.has_model());
        assert!(!hand.has_before());
        assert!(!hand.is_learning().unwrap());
        assert!(!hand.has_stored().unwrap());
        hand.delete().unwrap();
        assert!(!data.path().join("hand").exists());
    }

    #[test]
    fn every_file_but_the_lock_is_something_to_delete() {
        let (_data, hand) = setup();
        drop(hand.lock().unwrap());
        assert_eq!(names(&hand), [LOCK]);
        assert!(!hand.has_stored().unwrap());
        // A temp file that a kill left behind holds an answer too.
        for name in [ANSWERS, LOOK, MINE, BEFORE, ".answers.json.1.2.tmp"] {
            fs::write(hand.path(name), "damaged").unwrap();
            assert!(hand.has_stored().unwrap(), "{name}");
            fs::remove_file(hand.path(name)).unwrap();
        }
        assert!(!hand.has_stored().unwrap());
    }

    /// A test version of Notedown kept drawn lines in this file.
    #[test]
    fn a_file_that_is_not_known_is_left_alone_and_goes_with_the_delete() {
        let (_data, hand) = setup();
        hand.claim().unwrap();
        let old = hand.path("drawn.json");
        fs::write(&old, SECRET).unwrap();
        assert!(hand.has_stored().unwrap());
        hand.answer("a", text("b")).unwrap();
        assert_eq!(hand.answers().unwrap().len(), 1);
        assert_eq!(fs::read(&old).unwrap(), SECRET.as_bytes());
        hand.delete().unwrap();
        assert!(!hand.dir.exists());
    }

    #[test]
    fn a_missing_data_folder_is_not_created() {
        let (data, _) = setup();
        let gone = data.path().join("gone");
        let hand = HandFolder::at(&gone, "anna").unwrap();
        assert!(hand.keep_model(b"one").is_err());
        assert!(!gone.exists());
    }

    #[cfg(unix)]
    #[test]
    fn folders_are_0700_and_files_0600() {
        let (data, hand) = setup();
        let root = data.path().join("hand");
        fs::create_dir_all(&hand.dir).unwrap();
        for dir in [&root, &hand.dir] {
            set_mode(dir, 0o755);
        }
        hand.answer("a", text("b")).unwrap();
        hand.save_look(&json!({"slant": 1})).unwrap();
        hand.keep_model(b"one").unwrap();
        hand.keep_model(b"two").unwrap();
        let _lock = hand.lock().unwrap();
        assert_eq!(mode(&root), 0o700);
        assert_eq!(mode(&hand.dir), 0o700);
        assert_eq!(mode(&root.join(LOCK)), 0o600);
        assert_eq!(
            names(&hand),
            [LOCK, ANSWERS, BEFORE, LOOK, MINE].map(String::from)
        );
        for name in names(&hand) {
            assert_eq!(mode(&hand.path(&name)), 0o600, "{name}");
        }
    }

    #[test]
    fn an_invalid_name_is_refused() {
        for name in ["..", "a/b", "", ".lock"] {
            assert!(matches!(
                HandFolder::at(Path::new("data"), name),
                Err(Error::Name)
            ));
        }
    }

    #[test]
    fn everything_survives_a_reopen() {
        let (data, hand) = setup();
        hand.answer("one", text("hello")).unwrap();
        hand.answer("two", Some(Answer::LeaveOut)).unwrap();
        hand.answer("three", text("gone")).unwrap();
        hand.answer("three", None).unwrap();
        hand.save_look(&json!({"slant": 1})).unwrap();

        let again = HandFolder::at(data.path(), "anna").unwrap();
        let answers = again.answers().unwrap();
        assert_eq!(answers.len(), 2);
        assert_eq!(answers["one"], Answer::Text("hello".into()));
        assert_eq!(answers["two"], Answer::LeaveOut);
        assert_eq!(again.look().unwrap(), Some(json!({"slant": 1})));

        let on_disk: serde_json::Value =
            serde_json::from_slice(&fs::read(hand.path(ANSWERS)).unwrap()).unwrap();
        assert_eq!(
            on_disk,
            json!({"version": 1, "answers": {"one": {"text": "hello"}, "two": {"leaveOut": true}}})
        );
    }

    #[test]
    fn a_damaged_or_newer_file_is_an_error_and_stays() {
        let (_data, hand) = setup();
        hand.save_look(&json!(1)).unwrap();
        let broken = format!(r#"{{"version": 1, "answers": {{"a": "{SECRET}"}}}}"#);
        let newer = format!(r#"{{"version": 2, "{SECRET}": []}}"#);
        let leave_out = r#"{"version": 1, "answers": {"a": {"leaveOut": false}}}"#.to_string();
        for (bytes, is_version) in [
            (SECRET.to_string(), false),
            (broken, false),
            (leave_out, false),
            (newer, true),
        ] {
            fs::write(hand.path(ANSWERS), &bytes).unwrap();
            for e in [
                hand.answers().unwrap_err(),
                hand.answer("b", text("c")).unwrap_err(),
                hand.answer("b", None).unwrap_err(),
            ] {
                assert_eq!(matches!(e, Error::Version { .. }), is_version);
                assert_eq!(matches!(e, Error::Damaged { .. }), !is_version);
                let shown = format!("{e} {e:?}");
                assert!(shown.contains(".json") && shown.contains("newer version") == is_version);
                assert!(!shown.contains("Notedown"));
                assert!(!shown.contains("walrus"));
            }
            assert_eq!(fs::read(hand.path(ANSWERS)).unwrap(), bytes.as_bytes());
        }
    }

    #[test]
    fn debug_output_shows_only_the_count() {
        assert_eq!(
            format!("{:?}", Answer::Text(SECRET.into())),
            "Text(13 characters)"
        );
    }

    #[test]
    fn accounts_do_not_see_each_other_and_delete_removes_only_one() {
        let (data, anna) = setup();
        let ben = HandFolder::at(data.path(), "ben").unwrap();
        anna.answer("a", text("from anna")).unwrap();
        anna.keep_model(b"anna").unwrap();
        assert!(ben.answers().unwrap().is_empty());
        assert!(ben.model().unwrap().is_none());
        ben.keep_model(b"ben").unwrap();
        anna.delete().unwrap();
        assert!(!anna.dir.exists());
        assert!(anna.answers().unwrap().is_empty());
        assert_eq!(ben.model().unwrap().unwrap(), b"ben");
        assert!(data.path().exists());
    }

    /// The error must name `link`.
    fn assert_symlink<T>(result: Result<T, Error>, link: &Path) {
        match result {
            Err(Error::Link { path }) => assert_eq!(path, link),
            Err(e) => panic!("another error: {e}"),
            Ok(_) => panic!("the link was followed"),
        }
    }

    /// A folder of somebody else with the files of an account in it, mode 0755.
    fn foreign(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join(ANSWERS), r#"{"version":1,"answers":{}}"#).unwrap();
        fs::write(dir.join(LOOK), r#"{"version":1,"look":1}"#).unwrap();
        fs::write(dir.join(MINE), b"not ours").unwrap();
        fs::write(dir.join(BEFORE), b"not ours before").unwrap();
        set_mode(dir, 0o755);
    }

    /// Every path below `dir` with its mode and its bytes.
    fn snapshot(dir: &Path) -> BTreeMap<PathBuf, (u32, Vec<u8>)> {
        let mut all = BTreeMap::from([(dir.to_path_buf(), (mode(dir), Vec::new()))]);
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                all.extend(snapshot(&path));
            } else {
                all.insert(path.clone(), (mode(&path), fs::read(&path).unwrap()));
            }
        }
        all
    }

    /// `<data>/hand` or the account folder is a link to a foreign folder.
    fn linked(root_is_link: bool) -> (tempfile::TempDir, HandFolder, PathBuf, PathBuf) {
        let (data, hand) = setup();
        let target = data.path().join("elsewhere");
        let link = if root_is_link {
            foreign(&target.join("anna"));
            set_mode(&target, 0o755);
            hand.root.clone()
        } else {
            foreign(&target);
            fs::create_dir(&hand.root).unwrap();
            hand.dir.clone()
        };
        link_dir(&target, &link);
        (data, hand, target, link)
    }

    #[test]
    fn delete_never_follows_a_link() {
        for root_is_link in [true, false] {
            let (_data, hand, target, link) = linked(root_is_link);
            let start = snapshot(&target);
            assert_symlink(hand.delete(), &link);
            assert!(link.is_symlink());
            assert_eq!(snapshot(&target), start);
        }
    }

    #[test]
    fn a_write_never_follows_a_link() {
        for root_is_link in [true, false] {
            let (_data, hand, target, link) = linked(root_is_link);
            let start = snapshot(&target);
            assert_symlink(hand.answer("a", text("b")), &link);
            assert_symlink(hand.save_look(&json!(2)), &link);
            assert_symlink(hand.keep_model(b"new"), &link);
            assert_symlink(hand.swap_models(), &link);
            assert_eq!(snapshot(&target), start);
        }
    }

    #[test]
    fn lock_never_follows_a_link() {
        for root_is_link in [true, false] {
            let (_data, hand, target, link) = linked(root_is_link);
            let start = snapshot(&target);
            assert_symlink(hand.lock(), &link);
            assert_eq!(snapshot(&target), start);
        }
    }

    #[test]
    fn a_read_never_follows_a_link() {
        for root_is_link in [true, false] {
            let (_data, hand, _target, link) = linked(root_is_link);
            assert_symlink(hand.answers(), &link);
            assert_symlink(hand.look(), &link);
            assert_symlink(hand.model(), &link);
            assert!(!hand.has_model());
            assert!(!hand.has_before());
        }
    }

    #[test]
    fn the_data_folder_can_be_a_link() {
        let (data, _) = setup();
        let real = data.path().join("real");
        fs::create_dir(&real).unwrap();
        let link = data.path().join("link");
        link_dir(&real, &link);
        let hand = HandFolder::at(&link, "anna").unwrap();
        hand.keep_model(b"one").unwrap();
        assert_eq!(hand.model().unwrap().unwrap(), b"one");
        hand.delete().unwrap();
        assert!(!real.join("hand/anna").exists());
    }

    #[test]
    fn a_newer_look_is_refused_and_stays() {
        let (_data, hand) = setup();
        hand.save_look(&json!(1)).unwrap();
        let newer = format!(r#"{{"version": 2, "{SECRET}": 1}}"#);
        fs::write(hand.path(LOOK), &newer).unwrap();
        assert!(matches!(hand.look(), Err(Error::Version { .. })));
        assert!(matches!(
            hand.save_look(&json!(2)),
            Err(Error::Version { .. })
        ));
        assert_eq!(fs::read(hand.path(LOOK)).unwrap(), newer.as_bytes());
    }

    #[test]
    fn a_damaged_look_is_an_error_until_it_is_replaced() {
        let (_data, hand) = setup();
        hand.save_look(&json!(1)).unwrap();
        for damaged in [SECRET, r#"{"version": 1}"#] {
            fs::write(hand.path(LOOK), damaged).unwrap();
            assert!(matches!(hand.look(), Err(Error::Damaged { .. })));
            hand.save_look(&json!(2)).unwrap();
            assert_eq!(hand.look().unwrap(), Some(json!(2)));
        }
    }

    #[test]
    fn keep_model_keeps_the_one_before() {
        let (_data, hand) = setup();
        hand.keep_model(b"one").unwrap();
        assert!(!hand.has_before());
        assert!(hand.has_model());
        hand.keep_model(b"two").unwrap();
        assert!(hand.has_before());
        assert_eq!(hand.model().unwrap().unwrap(), b"two");
        assert_eq!(before(&hand).unwrap(), b"one");
    }

    #[test]
    fn swap_models_twice_is_the_start_again() {
        let (_data, hand) = setup();
        assert!(matches!(hand.swap_models(), Err(Error::NoModelBefore)));
        hand.keep_model(b"one").unwrap();
        assert!(matches!(hand.swap_models(), Err(Error::NoModelBefore)));
        assert_eq!(hand.model().unwrap().unwrap(), b"one");
        hand.keep_model(b"two").unwrap();
        hand.swap_models().unwrap();
        assert_eq!(hand.model().unwrap().unwrap(), b"one");
        assert_eq!(before(&hand).unwrap(), b"two");
        hand.swap_models().unwrap();
        assert_eq!(hand.model().unwrap().unwrap(), b"two");
        assert_eq!(before(&hand).unwrap(), b"one");
    }

    #[test]
    fn a_swap_killed_in_the_middle_loses_no_model() {
        // Killed after the first step: the swap did not happen.
        let (_data, hand) = setup();
        hand.keep_model(b"one").unwrap();
        hand.keep_model(b"two").unwrap();
        fs::write(hand.path(ASIDE), b"two").unwrap();
        hand.save_look(&json!(1)).unwrap();
        assert_eq!(hand.model().unwrap().unwrap(), b"two");
        assert_eq!(before(&hand).unwrap(), b"one");
        assert!(!hand.path(ASIDE).exists());

        // Killed after the second step: the next write finishes the swap.
        fs::write(hand.path(ASIDE), b"two").unwrap();
        fs::rename(hand.path(BEFORE), hand.path(MINE)).unwrap();
        assert!(hand.has_before());
        hand.save_look(&json!(2)).unwrap();
        assert_eq!(hand.model().unwrap().unwrap(), b"one");
        assert_eq!(before(&hand).unwrap(), b"two");
        assert!(!hand.path(ASIDE).exists());
    }

    #[test]
    fn a_failed_write_leaves_the_old_model() {
        let (_data, hand) = setup();
        hand.keep_model(b"one").unwrap();
        // A folder in the way: the old model cannot be copied there.
        fs::create_dir_all(hand.path(BEFORE).join("full")).unwrap();
        assert!(matches!(hand.keep_model(b"two"), Err(Error::Io { .. })));
        assert_eq!(hand.model().unwrap().unwrap(), b"one");
    }

    #[test]
    fn a_failed_write_leaves_the_old_answers() {
        let (_data, hand) = setup();
        hand.answer("a", text("old")).unwrap();
        // A folder with the name of a leftover: the write stops before it changes a file.
        fs::create_dir(hand.path(NEW)).unwrap();
        assert!(hand.answer("a", text("new")).is_err());
        assert_eq!(hand.answers().unwrap()["a"], Answer::Text("old".into()));
    }

    #[test]
    fn the_next_write_removes_only_our_leftovers() {
        let (_data, hand) = setup();
        hand.keep_model(b"one").unwrap();
        let ours = [NEW, ".answers.json.12.0.tmp", "..new.fchw.12.3.tmp"];
        let others = [".answers.json.x.0.tmp", ".notes.12.0.tmp", "own.tmp"];
        for name in ours.iter().chain(&others) {
            fs::write(hand.path(name), b"part").unwrap();
        }
        hand.save_look(&json!(1)).unwrap();
        for name in ours {
            assert!(!hand.path(name).exists(), "{name}");
        }
        for name in others {
            assert!(hand.path(name).exists(), "{name}");
        }
        assert_eq!(hand.model().unwrap().unwrap(), b"one");
    }

    #[test]
    fn overlapping_writes_lose_nothing() {
        let (data, hand) = setup();
        std::thread::scope(|s| {
            for t in 0..4 {
                let data = data.path();
                s.spawn(move || {
                    let hand = HandFolder::at(data, "anna").unwrap();
                    for i in 0..5 {
                        hand.answer(&format!("{t}-{i}"), text("x")).unwrap();
                    }
                });
            }
        });
        assert_eq!(hand.answers().unwrap().len(), 20);
    }

    #[test]
    fn one_learning_at_a_time_and_no_delete_meanwhile() {
        let (data, hand) = setup();
        let again = HandFolder::at(data.path(), "anna").unwrap();
        let ben = HandFolder::at(data.path(), "ben").unwrap();
        let lock = hand.lock().unwrap();
        assert!(matches!(again.lock(), Err(Error::Learning)));
        let _other_account = ben.lock().unwrap();
        // The learning itself and an answer still write.
        hand.keep_model(b"one").unwrap();
        again.answer("a", text("b")).unwrap();
        assert!(matches!(again.delete(), Err(Error::Learning)));
        assert_eq!(hand.model().unwrap().unwrap(), b"one");
        assert_eq!(hand.answers().unwrap().len(), 1);
        drop(lock);
        drop(again.lock().unwrap());
        let dir = hand.dir.clone();
        if cfg!(windows) {
            assert_busy(again.delete(), &dir);
            assert_eq!(hand.model().unwrap().unwrap(), b"one");
            drop(hand);
        }
        again.delete().unwrap();
        assert!(!dir.exists());
    }

    /// The error must name `dir`.
    fn assert_busy<T>(result: Result<T, Error>, dir: &Path) {
        match result {
            Err(Error::Busy { path }) => assert_eq!(path, dir),
            Err(e) => panic!("another error: {e}"),
            Ok(_) => panic!("a folder in use was removed"),
        }
    }

    /// All writes of a process, by name.
    fn writes(hand: &HandFolder) -> [(&'static str, Result<(), Error>); 6] {
        [
            ("answer", hand.answer("a", text("b"))),
            ("take back", hand.answer("a", None)),
            ("look", hand.save_look(&json!(1))),
            ("model", hand.keep_model(b"old")),
            ("swap", hand.swap_models()),
            ("lock", hand.lock().map(drop)),
        ]
    }

    #[test]
    fn a_process_from_before_a_removal_never_brings_the_folder_back() {
        let (data, hand) = setup();
        let _learning = hand.lock().unwrap();
        // The account is removed while it learns.
        let removed = remove::remove(data.path(), "anna");
        if cfg!(windows) {
            assert_busy(removed, &hand.dir);
            hand.keep_model(b"new").unwrap();
            return;
        }
        assert!(removed.unwrap());
        for (name, result) in writes(&hand) {
            assert!(matches!(result, Err(Error::Gone)), "{name}");
            assert!(!hand.dir.exists(), "{name}");
        }
        // The next account of that name has its own.
        let next = HandFolder::at(data.path(), "anna").unwrap();
        next.keep_model(b"new").unwrap();
        let before = names(&next);
        for (name, result) in writes(&hand) {
            assert!(matches!(result, Err(Error::Gone)), "{name}");
            assert_eq!(names(&next), before, "{name}");
        }
        assert_eq!(next.model().unwrap().unwrap(), b"new");
        // It learns while the old one still runs.
        drop(next.lock().unwrap());
    }

    #[test]
    fn a_process_from_before_a_delete_never_brings_the_folder_back() {
        let (data, look) = setup();
        look.save_look(&json!(1)).unwrap();
        let deleted = HandFolder::at(data.path(), "anna").unwrap().delete();
        if cfg!(windows) {
            assert_busy(deleted, &look.dir);
            look.save_look(&json!(2)).unwrap();
            assert_eq!(look.look().unwrap(), Some(json!(2)));
            return;
        }
        deleted.unwrap();
        assert!(matches!(look.save_look(&json!(2)), Err(Error::Gone)));
        assert!(!look.dir.exists());
    }

    #[test]
    fn a_folder_that_was_replaced_is_not_written_to() {
        let (data, first) = setup();
        first.keep_model(b"old").unwrap();
        first.keep_model(b"older").unwrap();
        let removed = remove::remove(data.path(), "anna");
        if cfg!(windows) {
            // It cannot be replaced while the first one has it open.
            assert_busy(removed, &first.dir);
            for (name, result) in writes(&first) {
                assert!(result.is_ok(), "{name}");
            }
            return;
        }
        assert!(removed.unwrap());
        let second = HandFolder::at(data.path(), "anna").unwrap();
        second.keep_model(b"new").unwrap();
        for (name, result) in writes(&first) {
            assert!(matches!(result, Err(Error::Gone)), "{name}");
        }
        assert_eq!(names(&second), [LOCK, MINE]);
        assert_eq!(second.model().unwrap().unwrap(), b"new");
    }

    /// On every system a folder with another lock file is the folder of somebody else.
    #[test]
    fn a_folder_with_another_lock_file_is_not_written_to() {
        let (_data, hand) = setup();
        hand.claim().unwrap();
        fs::remove_file(hand.path(LOCK)).unwrap();
        fs::write(hand.path(LOCK), "").unwrap();
        for (name, result) in writes(&hand) {
            assert!(matches!(result, Err(Error::Gone)), "{name}");
        }
        assert_eq!(names(&hand), [LOCK]);
    }

    #[test]
    fn delete_works_after_this_folder_wrote_something() {
        let (data, hand) = setup();
        let clone = hand.clone();
        for (name, result) in writes(&hand).into_iter().chain(writes(&clone)) {
            assert!(
                matches!(result, Ok(()) | Err(Error::NoModelBefore)),
                "{name}"
            );
        }
        clone.delete().unwrap();
        assert!(!hand.dir.exists() && !hand.has_stored().unwrap());
        // Nothing comes back, also not into the next folder of that name.
        let next = HandFolder::at(data.path(), "anna").unwrap();
        for _ in 0..2 {
            for hand in [&hand, &clone] {
                for (name, result) in writes(hand) {
                    assert!(matches!(result, Err(Error::Gone)), "{name}");
                }
            }
            next.claim().unwrap();
            assert_eq!(names(&next), [LOCK]);
        }
    }

    #[test]
    fn after_a_delete_nothing_is_written_also_without_a_write_before() {
        let (data, hand) = setup();
        let other = HandFolder::at(data.path(), "anna").unwrap();
        other.keep_model(b"one").unwrap();
        drop(other);
        hand.delete().unwrap();
        assert!(matches!(hand.claim(), Err(Error::Gone)));
        assert!(!hand.dir.exists());
    }

    #[test]
    fn a_delete_that_finds_nothing_is_the_end_too() {
        let (data, a) = setup();
        let b = HandFolder::at(data.path(), "anna").unwrap();
        fs::create_dir_all(&a.dir).unwrap();
        a.delete().unwrap();
        b.delete().unwrap();
        for (name, result) in writes(&b) {
            assert!(matches!(result, Err(Error::Gone)), "{name}");
        }
        assert!(!b.dir.exists());
        // Also without a folder of anybody, and nothing is created.
        let (data, hand) = setup();
        hand.delete().unwrap();
        assert!(matches!(hand.claim(), Err(Error::Gone)));
        assert_eq!(fs::read_dir(data.path()).unwrap().count(), 0);
    }

    /// What Windows says when another program has the folder open.
    fn refuse(hand: &HandFolder) -> Result<bool, Error> {
        Err(Error::Busy {
            path: hand.dir.clone(),
        })
    }

    #[test]
    fn a_refused_delete_changes_nothing() {
        let (_data, hand) = setup();
        // Before the first write the folder is still open to be claimed.
        fs::create_dir_all(&hand.dir).unwrap();
        assert_busy(hand.delete_with(|_| refuse(&hand)), &hand.dir);
        hand.keep_model(b"one").unwrap();
        assert_busy(hand.delete_with(|_| refuse(&hand)), &hand.dir);
        hand.clone().keep_model(b"two").unwrap();
        assert_eq!(before(&hand).unwrap(), b"one");
        // It is still this very folder that is claimed.
        fs::rename(hand.path(LOCK), hand.path("old")).unwrap();
        fs::write(hand.path(LOCK), "").unwrap();
        assert!(matches!(hand.claim(), Err(Error::Gone)));
    }

    #[test]
    fn a_refused_delete_never_claims_the_folder_of_somebody_else() {
        let (_data, hand) = setup();
        hand.claim().unwrap();
        replace_lock_file(&hand);
        let refused = hand.delete_with(|_| panic!("it is not removed"));
        assert!(matches!(refused, Err(Error::Gone)));
        for (name, result) in writes(&hand) {
            assert!(matches!(result, Err(Error::Gone)), "{name}");
        }
        assert_eq!(names(&hand), [LOCK]);
    }

    /// For every system: Windows refuses to remove the folder while its lock file is open.
    fn replace_lock_file(hand: &HandFolder) {
        fs::remove_file(hand.path(LOCK)).unwrap();
        fs::write(hand.path(LOCK), "").unwrap();
    }

    /// All reads that can fail, by name.
    fn reads(hand: &HandFolder) -> [(&'static str, Result<(), Error>); 5] {
        [
            ("answers", hand.answers().map(drop)),
            ("look", hand.look().map(drop)),
            ("model", hand.model().map(drop)),
            ("stored", hand.has_stored().map(drop)),
            ("learning", hand.is_learning().map(drop)),
        ]
    }

    /// `old` is from before the folder that `next` fills here.
    fn assert_next_is_safe_from(old: &HandFolder, next: &HandFolder) {
        next.answer("a", text(SECRET)).unwrap();
        next.save_look(&json!(1)).unwrap();
        next.keep_model(b"one").unwrap();
        next.keep_model(b"two").unwrap();
        // What an earlier delete left stays too: nothing at all is changed.
        fs::create_dir(next.root.join(".removed-anna-0123456789abcdef")).unwrap();
        let start = snapshot(&next.root);
        for old in [old, &old.clone()] {
            for (name, result) in reads(old) {
                assert!(matches!(result, Err(Error::Gone)), "{name}");
            }
            assert!(!old.has_model() && !old.has_before());
            assert!(matches!(old.delete(), Err(Error::Gone)));
        }
        assert_eq!(snapshot(&next.root), start);
        assert_eq!(next.model().unwrap().unwrap(), b"two");
    }

    /// Without a folder there is nothing to read and nothing to delete.
    fn assert_empty_after(next: &HandFolder, old: &HandFolder) {
        next.delete().unwrap();
        for (name, result) in reads(old) {
            assert!(result.is_ok(), "{name}");
        }
        assert!(old.model().unwrap().is_none());
        old.delete().unwrap();
    }

    #[test]
    fn the_next_folder_is_safe_from_one_that_was_removed() {
        let (data, old) = setup();
        old.keep_model(b"old").unwrap();
        let removed = remove::remove(data.path(), "anna");
        if cfg!(windows) {
            assert_busy(removed, &old.dir);
            return;
        }
        assert!(removed.unwrap());
        let next = HandFolder::at(data.path(), "anna").unwrap();
        assert_next_is_safe_from(&old, &next);
        assert_empty_after(&next, &old);
    }

    #[test]
    fn the_next_folder_is_safe_from_one_that_was_deleted() {
        let (data, old) = setup();
        old.keep_model(b"old").unwrap();
        old.delete().unwrap();
        let next = HandFolder::at(data.path(), "anna").unwrap();
        assert_next_is_safe_from(&old, &next);
        assert_empty_after(&next, &old);
    }

    #[test]
    fn the_next_folder_is_safe_from_one_with_another_lock_file() {
        let (data, old) = setup();
        old.claim().unwrap();
        replace_lock_file(&old);
        let next = HandFolder::at(data.path(), "anna").unwrap();
        assert_next_is_safe_from(&old, &next);
    }

    /// The moment between the check and the read, when somebody replaces the folder.
    #[test]
    fn a_folder_that_is_replaced_during_a_read_is_not_read() {
        let (_data, hand) = setup();
        hand.keep_model(b"one").unwrap();
        let found = hand.read_own(|| {
            replace_lock_file(&hand);
            Ok(fs::read(hand.path(MINE)).unwrap())
        });
        assert!(matches!(found, Err(Error::Gone)));
    }

    /// Without a write there is no folder it began with.
    #[test]
    fn without_a_claim_the_folder_that_is_there_is_read_and_deleted() {
        let (data, hand) = setup();
        let first = HandFolder::at(data.path(), "anna").unwrap();
        first.keep_model(b"first").unwrap();
        assert_eq!(hand.model().unwrap().unwrap(), b"first");
        first.delete().unwrap();
        assert!(hand.model().unwrap().is_none());
        let next = HandFolder::at(data.path(), "anna").unwrap();
        next.keep_model(b"next").unwrap();
        assert_eq!(hand.model().unwrap().unwrap(), b"next");
        assert!(hand.has_model() && hand.has_stored().unwrap());
        drop(next);
        hand.delete().unwrap();
        assert!(!hand.dir.exists());
    }

    /// The folder has its new name already, but could not be deleted as a whole.
    #[test]
    fn an_unfinished_delete_is_the_end_of_this_folder() {
        let (_data, hand) = setup();
        hand.keep_model(b"one").unwrap();
        let left = hand.root.join(".removed-anna-0123456789abcdef");
        let unfinished = hand.delete_with(|_| {
            // Nothing of it is open here, else Windows refuses this.
            fs::rename(&hand.dir, &left).unwrap();
            Err(Error::Io {
                path: left.clone(),
                source: ErrorKind::PermissionDenied.into(),
            })
        });
        assert!(matches!(unfinished, Err(Error::Io { .. })));
        assert!(matches!(hand.claim(), Err(Error::Gone)));
        assert!(!hand.dir.exists() && hand.has_stored().unwrap());
        hand.delete().unwrap();
        assert!(!left.exists() && !hand.has_stored().unwrap());
    }

    /// Reading needs no lock, but on Windows an open file keeps the folder where it is.
    #[test]
    fn a_reading_clone_is_never_in_the_way_of_a_delete() {
        for _ in 0..20 {
            let (_data, hand) = setup();
            hand.keep_model(&[7; 100_000]).unwrap();
            let clone = hand.clone();
            let reads = std::sync::Barrier::new(2);
            std::thread::scope(|s| {
                s.spawn(|| {
                    assert!(clone.has_model());
                    reads.wait();
                    while clone.model().unwrap().is_some() {
                        let _ = (clone.has_model(), clone.has_before());
                        let _ = clone.has_stored();
                    }
                });
                reads.wait();
                hand.delete().unwrap();
            });
        }
    }

    #[test]
    fn a_writing_clone_never_brings_the_folder_back() {
        for _ in 0..10 {
            let (_data, hand) = setup();
            hand.claim().unwrap();
            let clone = hand.clone();
            let writes = std::sync::Barrier::new(2);
            std::thread::scope(|s| {
                s.spawn(|| {
                    writes.wait();
                    for i in 0.. {
                        let written = match i % 3 {
                            0 => clone.answer("a", text("b")),
                            1 => clone.save_look(&json!(i)),
                            _ => clone.keep_model(b"one"),
                        };
                        match written {
                            Ok(()) => {}
                            Err(Error::Gone) => break,
                            Err(e) => panic!("write {i}: {e}"),
                        }
                    }
                });
                writes.wait();
                hand.delete().unwrap();
            });
            assert!(!hand.dir.exists() && !hand.has_stored().unwrap());
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_removal_is_refused_while_another_one_has_the_folder_open() {
        let (data, hand) = setup();
        let other = HandFolder::at(data.path(), "anna").unwrap();
        hand.answer("a", text("b")).unwrap();
        hand.keep_model(b"one").unwrap();
        other.keep_model(b"two").unwrap();
        let start = snapshot(&hand.dir);
        assert_busy(hand.delete(), &hand.dir);
        assert_busy(remove::remove(data.path(), "anna"), &hand.dir);
        assert_eq!(snapshot(&hand.dir), start);
        assert!(remove::sweep(data.path()).is_empty());
        assert!(!remove::has_leftover(data.path(), "anna").unwrap());
        // Both work on.
        other.save_look(&json!(1)).unwrap();
        hand.answer("c", text("d")).unwrap();
        drop(other);
        hand.delete().unwrap();
        assert!(!hand.dir.exists() && !hand.has_stored().unwrap());
    }

    #[test]
    fn a_learning_is_seen_without_a_change() {
        let (data, hand) = setup();
        let other = HandFolder::at(data.path(), "anna").unwrap();
        hand.answer("a", text("b")).unwrap();
        let before = names(&hand);
        assert!(!other.is_learning().unwrap());
        assert_eq!(names(&hand), before);
        let lock = hand.lock().unwrap();
        assert!(other.is_learning().unwrap());
        drop(lock);
        assert!(!other.is_learning().unwrap());
    }

    /// A probe takes the learning lock for a moment. A learning that starts then must not fail.
    #[test]
    fn asking_never_stops_a_learning_from_starting() {
        let (data, hand) = setup();
        drop(hand.lock().unwrap());
        let other = HandFolder::at(data.path(), "anna").unwrap();
        std::thread::scope(|s| {
            s.spawn(|| (0..300).for_each(|_| assert!(other.is_learning().is_ok())));
            for _ in 0..100 {
                drop(hand.lock().unwrap());
            }
        });
    }

    /// `answers.json` was written by Notedown 0.3.0. `look.json` is made by hand in its format.
    fn notedown(name: &str) -> Vec<u8> {
        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        fs::read(crate_dir.join("tests/data/v0.3.0").join(name)).unwrap()
    }

    #[test]
    fn a_folder_of_notedown_0_3_0_is_read_answered_swapped_and_deleted() {
        let (data, hand) = setup();
        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mine = fs::read(crate_dir.join("../tests/fixtures/tiny.fchw")).unwrap();
        // The same model with one more byte, so that a swap can be seen.
        let older = [&mine[..], b"\n"].concat();
        let dir = data.path().join("hand/anna");
        fs::create_dir_all(&dir).unwrap();
        let answers = notedown("answers.json");
        for (name, bytes) in [
            ("../.lock", &Vec::new()),
            (".lock", &Vec::new()),
            ("answers.json", &answers),
            ("look.json", &notedown("look.json")),
            ("mine.fchw", &mine),
            ("before.fchw", &older),
        ] {
            fs::write(dir.join(name), bytes).unwrap();
        }

        // Read.
        assert!(hand.has_stored().unwrap() && !hand.is_learning().unwrap());
        let read = hand.answers().unwrap();
        assert_eq!(read.len(), 2);
        assert_eq!(
            read["de04b0fbae3fcd00"],
            Answer::Text("A cab at the back".into())
        );
        assert_eq!(read["00aa11bb22cc33dd"], Answer::LeaveOut);
        let value = hand.look().unwrap().unwrap();
        // The numbers that only Notedown knows.
        for (field, number) in [("waiting", 4), ("unreadable", 1), ("landscape", 2)] {
            assert_eq!(value[field], number, "{field}");
        }
        let mut look: Look = serde_json::from_value(value.clone()).unwrap();
        look.apply(&read);
        assert_eq!((look.good, look.left_out, look.practice), (53, 4, 6));
        assert_eq!(look.rare, "JQz");
        assert_eq!(look.ask.len(), 1);
        assert_eq!(look.ask[0].id, "99ee88dd77cc66bb");
        assert!(hand.has_model() && hand.has_before());
        assert_eq!(hand.model().unwrap().unwrap(), mine);

        // Answered. Without the new answer the file is again the one of 0.3.0.
        hand.answer("99ee88dd77cc66bb", text("back again")).unwrap();
        assert_eq!(hand.answers().unwrap().len(), 3);
        hand.answer("99ee88dd77cc66bb", None).unwrap();
        assert_eq!(fs::read(dir.join("answers.json")).unwrap(), answers);
        hand.save_look(&value).unwrap();
        assert_eq!(hand.look().unwrap().unwrap(), value);
        assert_eq!(
            fs::read(dir.join("look.json")).unwrap(),
            notedown("look.json")
        );

        // Swapped.
        hand.swap_models().unwrap();
        assert_eq!(fs::read(dir.join("mine.fchw")).unwrap(), older);
        assert_eq!(fs::read(dir.join("before.fchw")).unwrap(), mine);
        assert_eq!(
            names(&hand),
            [LOCK, ANSWERS, BEFORE, LOOK, MINE].map(String::from)
        );

        // Deleted.
        hand.delete().unwrap();
        assert!(!dir.exists());
        assert!(!hand.has_stored().unwrap());
        let left: Vec<_> = fs::read_dir(data.path().join("hand"))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left, [LOCK]);
    }

    #[test]
    fn a_look_comes_back_exactly_as_it_was_saved() {
        let (data, hand) = setup();
        let look = json!({
            "good": 1, "leftOut": 2, "practice": 6, "rare": "JQ",
            "ask": [{
                "id": "a", "text": "one", "note": "", "page": 0,
                "strokes": [[[12.3, 0.1], [7.0, -1.3]]],
            }],
            "waiting": 4,
            "notKnownHere": {"deep": [null, true, "ä", {"more": -1}]},
        });
        // All of it is replaced, nothing of the old one stays.
        hand.save_look(&json!({"old": 1, "good": 9})).unwrap();
        hand.save_look(&look).unwrap();
        let again = HandFolder::at(data.path(), "anna").unwrap();
        assert_eq!(again.look().unwrap(), Some(look.clone()));
        let on_disk: serde_json::Value =
            serde_json::from_slice(&fs::read(hand.path(LOOK)).unwrap()).unwrap();
        assert_eq!(on_disk, json!({"version": 1, "look": look}));
    }
}
