//! Learns a handwriting from pen strokes and writes a new model file.
//!
//! `cargo run --release --features train --example learn -- MODEL SAMPLES.json OUT.fchw [NAME]`
//!
//! SAMPLES.json is a list of lines a person wrote by hand:
//!
//! ```json
//! [
//!   { "text": "Hello there", "strokes": [[[0.0, 0.0], [1.5, 2.0]]], "checked": true }
//! ]
//! ```
//!
//! The points are x, y in any unit, the same for all lines, and y goes down.
//! `checked` says that the text is surely right, it can be left out. Train only
//! with the writing of a person who agreed to it. The texts are private, so
//! this program names a sample only by its number in the file, from 1 on.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use gargot::train::{LearnOptions, Learned, Report, Sample, Skip, TrainError, Verdict};
use gargot::{Control, Model, Readable};
use serde::Deserialize;

const USAGE: &str = "usage: learn MODEL SAMPLES.json OUT.fchw [NAME]";
const FORM: &str = r#"{ "text": "...", "strokes": [[[x, y], ...], ...], "checked": false }, with numbers for x and y"#;

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            let _ = writeln!(std::io::stderr(), "{message}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[OsString]) -> Result<(), String> {
    let (base, samples, out, name) = match args {
        [base, samples, out] => (base, samples, out, "mine"),
        [base, samples, out, name] => {
            let name = name.to_str().ok_or("NAME must be plain text")?;
            (base, samples, out, name)
        }
        _ => return Err(USAGE.into()),
    };
    let [base, samples, out] = [base, samples, out].map(Path::new);
    // Before the long work, not after it.
    check_free(out)?;
    let base = read_model(base)?;
    let samples = parse(&read(samples)?)?;
    let learned = learn(&base, name, &samples)?;
    finish(&learned.model, &learned.report.into(), out)
}

/// Saves the model first, then says how it went.
fn finish(model: &Model, went: &Went, out: &Path) -> Result<(), String> {
    let (path, not_out) = save_anywhere(out, &model.to_bytes())?;
    let saved = format!("The model is saved in {}", path.display());
    tell(&format!("{}{saved}\n{}", summary(went), doubts(&went.bad)));
    // It is not where it should be, so this is still an error.
    not_out.map_or(Ok(()), |why| Err(format!("{why}\n{saved} instead")))
}

/// What is told about the learning.
struct Went {
    used: usize,
    rounds: usize,
    readable: Readable,
    bad: Bad,
}

impl From<Report> for Went {
    fn from(report: Report) -> Went {
        Went {
            used: report.used,
            rounds: report.rounds,
            readable: report.readable,
            bad: Bad {
                ask: report.ask,
                dropped: report.dropped,
                skipped: report.skipped,
            },
        }
    }
}

/// The places of the samples that are not good to learn from, from 0 on.
#[derive(Default)]
struct Bad {
    ask: Vec<usize>,
    dropped: Vec<usize>,
    skipped: Vec<(usize, Skip)>,
}

impl Bad {
    fn of(verdicts: impl IntoIterator<Item = Verdict>) -> Bad {
        let mut bad = Bad::default();
        for (i, verdict) in verdicts.into_iter().enumerate() {
            match verdict {
                Verdict::Ask => bad.ask.push(i),
                Verdict::Drop => bad.dropped.push(i),
                Verdict::Skip(skip) => bad.skipped.push((i, skip)),
                _ => {}
            }
        }
        bad
    }
}

/// The model is saved by now, so it does not matter if nobody reads this.
fn tell(text: &str) {
    let _ = std::io::stdout().write_all(text.as_bytes());
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

fn read_model(path: &Path) -> Result<Model, String> {
    Model::from_bytes(&read(path)?).map_err(|e| {
        let path = path.display();
        format!(
            "cannot use the model {path}: {e}\n\
             Take a model from https://github.com/jordiboehme/gargot/releases"
        )
    })
}

/// The samples of the file. An error never repeats what is in the file, as the
/// messages of serde_json would.
fn parse(json: &[u8]) -> Result<Vec<Sample>, String> {
    #[derive(Deserialize)]
    struct Entry {
        text: String,
        strokes: Vec<Vec<[f64; 2]>>,
        #[serde(default)]
        checked: bool,
    }

    // The mark some editors put before the text.
    let json = json.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(json);
    let all: Vec<serde_json::Value> = serde_json::from_slice(json).map_err(|e| {
        if e.is_data() {
            format!("the file with the samples must be a list of {FORM}")
        } else {
            format!(
                "the file with the samples is not valid JSON: look at line {}, column {}",
                e.line(),
                e.column()
            )
        }
    })?;
    let sample = |(i, value)| match serde_json::from_value(value) {
        Ok(Entry {
            text,
            strokes,
            checked,
        }) => Ok(Sample::new(text, strokes).checked(checked)),
        Err(_) => Err(format!("sample {} must look like {FORM}", i + 1)),
    };
    all.into_iter().enumerate().map(sample).collect()
}

/// Learns on another thread and shows the progress in place meanwhile.
fn learn(base: &Model, name: &str, samples: &[Sample]) -> Result<Learned, String> {
    let (options, control) = (LearnOptions::default(), Control::new());
    let learned = std::thread::scope(|s| {
        let learning = s.spawn(|| base.learn(name, samples, &options, &control));
        let mut err = std::io::stderr();
        let shown = err.is_terminal();
        while !learning.is_finished() {
            if shown {
                let _ = write!(err, "\rlearning: {:3.0} %", 100.0 * control.progress());
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        let learned = learning.join();
        if shown {
            let done = matches!(learned, Ok(Ok(_)));
            let _ = writeln!(err, "{}", if done { "\rlearning: done " } else { "" });
        }
        learned
    });
    learned
        .map_err(|_| "the learning stopped, this is a fault in Gargot: please report it")?
        .map_err(|e| {
            let mut text = what_to_do(&e);
            if let TrainError::TooLittle { .. } = e
                && let Ok(judged) = base.judge(samples, &options, &Control::new())
            {
                let bad = Bad::of(judged.into_iter().map(|j| j.verdict));
                text = format!("{text}\n{}", doubts(&bad));
            }
            text.trim_end().to_owned()
        })
}

/// The error, and how to go on.
fn what_to_do(e: &TrainError) -> String {
    let advice = match e {
        TrainError::TooLittle { .. } => {
            "Add more lines, or set \"checked\" to true where the text is surely right"
        }
        TrainError::NoGain => {
            "Check that every text belongs to its strokes and that the texts differ, or add more lines that are written clearly"
        }
        TrainError::Unreadable => "Add more lines that are written clearly",
        TrainError::Damaged => {
            "Check that all strokes have the same unit and that no number is far too large"
        }
        _ => return e.to_string(),
    };
    format!("{e}\n{advice}")
}

fn summary(went: &Went) -> String {
    format!(
        "Lines used: {}\n\
         Samples to look at, their text may be wrong: {}\n\
         Samples left out, their text is wrong: {}\n\
         Rounds of learning: {}\n\
         Test words that can be read: {} of {}\n",
        went.used,
        went.bad.ask.len(),
        went.bad.dropped.len(),
        went.rounds,
        went.readable.passed,
        went.readable.tries
    )
}

/// The numbers of the samples that are not good to learn from, and why. Never
/// a letter of a text.
fn doubts(bad: &Bad) -> String {
    let number = |i: &usize| (i + 1).to_string();
    let mut wrong = [&bad.ask[..], &bad.dropped].concat();
    wrong.sort();
    let wrong: Vec<String> = wrong.iter().map(number).collect();
    let mut skipped: Vec<(String, Vec<String>)> = Vec::new();
    for (i, skip) in &bad.skipped {
        let why = reason(skip);
        match skipped.iter_mut().find(|(other, _)| *other == why) {
            Some((_, numbers)) => numbers.push(number(i)),
            None => skipped.push((why, vec![number(i)])),
        }
    }
    let mut out = String::new();
    if !wrong.is_empty() {
        out += &format!(
            "The text seems wrong in these samples in the file: {}\n\
             Correct the text, or set \"checked\" to true if it is right\n",
            wrong.join(", ")
        );
    }
    if !skipped.is_empty() {
        out += "Nothing can be learned from these samples in the file:\n";
        for (why, numbers) in skipped {
            out += &format!("- {why}: {}\n", numbers.join(", "));
        }
        out += "Setting \"checked\" does not help them: correct them or leave them out\n";
    }
    out
}

fn reason(skip: &Skip) -> String {
    match skip {
        // Its own message names the letters.
        Skip::UnknownLetters(_) => "the text has letters the model does not know".into(),
        Skip::TooShort | Skip::NoInk | Skip::TooLong | Skip::Jumps => skip.to_string(),
        _ => "another reason".into(),
    }
}

/// An error when `out` cannot be written. Tried with an empty file, as that is
/// the only sure way to know.
fn check_free(out: &Path) -> Result<(), String> {
    let name = out.as_os_str().to_string_lossy();
    if out.file_name().is_none() || name.ends_with(std::path::is_separator) {
        return Err("OUT must be the name of a file, not empty and not a folder".into());
    }
    create(out).map_err(|e| problem(out, &e))?;
    std::fs::remove_file(out).map_err(|e| problem(out, &e))
}

/// Why `out` cannot be written, and what to do.
fn problem(out: &Path, e: &std::io::Error) -> String {
    let path = out.display();
    let folder = out.parent().filter(|p| !p.as_os_str().is_empty());
    match e.kind() {
        ErrorKind::AlreadyExists => {
            format!("{path} exists already and is not overwritten: choose another name")
        }
        ErrorKind::NotFound if folder.is_some_and(|folder| !folder.exists()) => {
            format!("the folder of {path} does not exist: make it first")
        }
        _ => format!("cannot write {path}: {e}\nChoose another name or another folder"),
    }
}

/// A new file, never one that is there.
fn create(path: &Path) -> std::io::Result<File> {
    OpenOptions::new().write(true).create_new(true).open(path)
}

/// Saves a learned model as `out`, and when that fails under a free name
/// beside it: it took long to learn. Says where it is, and why it is not `out`.
fn save_anywhere(out: &Path, bytes: &[u8]) -> Result<(PathBuf, Option<String>), String> {
    let Err(e) = save(out, bytes) else {
        return Ok((out.into(), None));
    };
    let why = problem(out, &e);
    for number in 1..1000 {
        let other = out.with_file_name(format!("learned-{number}.fchw"));
        if other.symlink_metadata().is_ok() {
            continue;
        }
        match save(&other, bytes) {
            Ok(()) => return Ok((other, Some(why))),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(_) => break,
        }
    }
    Err(format!(
        "{why}\nNo other name beside it works either: the model is lost"
    ))
}

/// Writes a new file, never over another one. It is there as a whole or not at
/// all: the bytes go to another name first.
fn save(out: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let now = std::time::UNIX_EPOCH
        .elapsed()
        .unwrap_or_default()
        .as_nanos();
    let part = out.with_file_name(format!(".gargot-{}-{now}.part", std::process::id()));
    let mut file = create(&part)?;
    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    let moved = written.and_then(|()| {
        // A move goes over what is there. This takes the name, and only the
        // empty file made here is replaced.
        create(out)?;
        std::fs::rename(&part, out).inspect_err(|_| {
            let _ = std::fs::remove_file(out);
        })
    });
    if moved.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    moved
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    /// A folder of its own for a test, gone at its end.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let folder = std::env::temp_dir().join(format!("gargot-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&folder).unwrap();
            Folder(folder)
        }

        fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        }

        /// What is in it, sorted.
        fn names(&self) -> Vec<String> {
            let all = std::fs::read_dir(&self.0).unwrap();
            let name = |f: std::io::Result<std::fs::DirEntry>| f.unwrap().file_name();
            let mut names: Vec<String> = all.map(|f| name(f).into_string().unwrap()).collect();
            names.sort();
            names
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn go(args: &[&Path]) -> Result<(), String> {
        run(&args
            .iter()
            .map(|a| a.as_os_str().to_owned())
            .collect::<Vec<_>>())
    }

    fn tiny() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny.fchw")
    }

    const ONE: &[u8] = br#"[{ "text": "abca", "strokes": [[[0, 0], [1.5, 2]]] }]"#;

    #[test]
    fn samples_are_read() {
        let found = parse(ONE).unwrap();
        let expected = Sample::new("abca", vec![vec![[0.0, 0.0], [1.5, 2.0]]]);
        assert_eq!(found, [expected]);
        let checked = parse(br#"[{ "text": "a", "strokes": [], "checked": true }]"#).unwrap();
        assert!(checked[0].checked);
        // Some editors put a mark at the start of the file.
        assert_eq!(parse(&[b"\xEF\xBB\xBF", ONE].concat()).unwrap(), found);
    }

    #[test]
    fn a_bad_sample_is_named_by_its_number_and_never_by_its_text() {
        let good = r#"{ "text": "secret", "strokes": [] }"#;
        for bad in [
            r#"{ "text": "secret", "strokes": "secret" }"#,
            r#"{ "text": "secret", "strokes": [[["secret", 1]]] }"#,
            r#"{ "text": "secret", "strokes": [[[1, 2, 3]]] }"#,
            r#"{ "text": "secret" }"#,
            r#""secret""#,
        ] {
            let e = parse(format!("[{good}, {bad}]").as_bytes()).unwrap_err();
            assert!(e.starts_with("sample 2 must look like"), "{e}");
            assert!(!e.contains("secret"), "{e}");
        }
        let e = parse(b"{ \"secret\": 1 }").unwrap_err();
        assert!(e.contains("must be a list") && !e.contains("secret"), "{e}");
        let e = parse(b"[\n{ \"secret\" 1 }]").unwrap_err();
        assert!(e.contains("line 2, column") && !e.contains("secret"), "{e}");
    }

    #[test]
    fn a_file_that_is_there_stays_as_it_is() {
        let folder = Folder::new("exists");
        let samples = folder.file("samples.json", ONE);
        let out = folder.file("out.fchw", b"mine");
        let e = go(&[&tiny(), &samples, &out]).unwrap_err();
        assert!(e.contains("exists already"), "{e}");
        assert!(save(&out, b"new").is_err());
        assert_eq!(std::fs::read(&out).unwrap(), b"mine");
        assert_eq!(folder.names(), ["out.fchw", "samples.json"]);
        let new = folder.0.join("new.fchw");
        save(&new, b"new").unwrap();
        assert_eq!(std::fs::read(&new).unwrap(), b"new");
        assert_eq!(folder.names(), ["new.fchw", "out.fchw", "samples.json"]);
    }

    /// The model file is not there, so these are found before anything else.
    #[test]
    fn an_out_that_cannot_be_written_is_found_at_the_start() {
        let folder = Folder::new("start");
        let file = folder.file("samples.json", ONE);
        let slash = format!("{}/", folder.0.join("out").display());
        let long = folder.0.join("x".repeat(400));
        for (out, expected) in [
            (Path::new(""), "OUT must be the name of a file"),
            (Path::new(&slash), "OUT must be the name of a file"),
            (&folder.0.join(".."), "OUT must be the name of a file"),
            (&long, "xxxx"),
            (&file.join("out"), "samples.json"),
            (&folder.0.join("no/out"), "make it first"),
        ] {
            let e = go(&[&folder.0.join("no model"), &file, out]).unwrap_err();
            assert!(e.contains(expected), "{}: {e}", out.display());
        }
        check_free(&folder.0.join("out")).unwrap();
        assert_eq!(folder.names(), ["samples.json"]);
    }

    #[test]
    fn a_learned_model_is_never_lost() {
        let folder = Folder::new("beside");
        // Somebody made it while the model learned.
        let out = folder.file("out.fchw", b"other");
        for (name, model) in [("learned-1.fchw", b"first"), ("learned-2.fchw", b"again")] {
            let (path, why) = save_anywhere(&out, model).unwrap();
            assert_eq!(path, folder.0.join(name));
            assert!(why.unwrap().contains("exists already"));
            assert_eq!(std::fs::read(path).unwrap(), model);
        }
        assert_eq!(std::fs::read(&out).unwrap(), b"other");
        let names = ["learned-1.fchw", "learned-2.fchw", "out.fchw"];
        assert_eq!(folder.names(), names);
        let free = folder.0.join("free.fchw");
        assert_eq!(save_anywhere(&free, b"new").unwrap(), (free, None));
        let e = save_anywhere(&folder.0.join("no/out"), b"new").unwrap_err();
        assert!(e.contains("the model is lost"), "{e}");
    }

    #[test]
    fn too_few_lines_name_the_skipped_samples() {
        let strokes = "[[[0, 0], [1.5, 2]]]";
        let samples = [
            ("abca", strokes),
            ("zabc", strokes),
            ("ab", strokes),
            ("abcz", strokes),
            ("abca", "[]"),
        ];
        let sample = |(text, strokes)| format!(r#"{{ "text": "{text}", "strokes": {strokes} }}"#);
        let samples = samples.map(sample).join(",");
        let folder = Folder::new("skipped");
        let samples = folder.file("samples.json", format!("[{samples}]").as_bytes());
        let e = go(&[&tiny(), &samples, &folder.0.join("out")]).unwrap_err();
        for expected in [
            "at least 50 are needed",
            "the text has letters the model does not know: 2, 4\n",
            "the text has fewer than 4 letters: 3\n",
            "there is no ink to learn from: 5\n",
        ] {
            assert!(e.contains(expected), "{e}");
        }
        assert!(!e.contains('z') && !e.contains("abc"), "{e}");
    }

    #[test]
    fn errors_say_what_to_do() {
        let folder = Folder::new("errors");
        let samples = folder.file("samples.json", ONE);
        let out = folder.0.join("out.fchw");
        let said = |args: &[&Path], expected: &str| {
            let e = go(args).unwrap_err();
            assert!(e.contains(expected), "{e}");
            assert!(!out.exists());
        };
        said(&[&tiny()], "usage: learn MODEL");
        said(&[&folder.0.join("no"), &samples, &out], "cannot read");
        said(&[&samples, &samples, &out], "Take a model from");
        said(
            &[&tiny(), &samples, &folder.0.join("no/out")],
            "make it first",
        );
        said(
            &[&tiny(), &samples, &out],
            "at least 50 are needed\nAdd more lines",
        );
    }

    #[test]
    fn the_model_is_saved_whatever_happens_to_out() {
        let folder = Folder::new("finish");
        let model = std::fs::read(tiny()).unwrap();
        let model = Model::from_bytes(&model).unwrap();
        let out = folder.0.join("out.fchw");
        finish(&model, &went(), &out).unwrap();
        let e = finish(&model, &went(), &out).unwrap_err();
        assert!(e.contains("exists already"), "{e}");
        assert!(e.ends_with("learned-1.fchw instead"), "{e}");
        assert_eq!(folder.names(), ["learned-1.fchw", "out.fchw"]);
        for name in folder.names() {
            let saved = std::fs::read(folder.0.join(name)).unwrap();
            assert_eq!(saved, model.to_bytes());
        }
    }

    fn went() -> Went {
        Went {
            used: 60,
            rounds: 30,
            readable: Readable {
                passed: 62,
                tries: 80,
            },
            bad: Bad::of([
                Verdict::Use,
                Verdict::Drop,
                Verdict::Skip(Skip::UnknownLetters("ü".into())),
                Verdict::Ask,
                Verdict::Skip(Skip::Jumps),
                Verdict::Drop,
            ]),
        }
    }

    #[test]
    fn the_result_is_told_with_numbers_of_samples() {
        let expected = "Lines used: 60\n\
            Samples to look at, their text may be wrong: 1\n\
            Samples left out, their text is wrong: 2\n\
            Rounds of learning: 30\n\
            Test words that can be read: 62 of 80\n";
        assert_eq!(summary(&went()), expected);

        let told = doubts(&went().bad);
        for expected in [
            "seems wrong in these samples in the file: 2, 4, 6\n",
            "the model does not know: 3\n",
            "the strokes jump much farther than those of the other samples: 5\n",
        ] {
            assert!(told.contains(expected), "{told}");
        }
        // Not even a letter of a text.
        assert!(!told.contains('ü'), "{told}");
        assert_eq!(doubts(&Bad::of([Verdict::Use])), "");
    }
}
