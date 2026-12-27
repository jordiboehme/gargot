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
use std::fs::OpenOptions;
use std::io::{IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use gargot::train::{Judgement, LearnOptions, Learned, Report, Sample, TrainError, Verdict};
use gargot::{Control, Model};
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
    let Learned { model, report } = learn(&base, name, &samples)?;
    save(out, &model.to_bytes())?;

    let mut text = summary(&report);
    if report.used < samples.len() {
        // The new model knows the hand, so it says best which ones to look at.
        let judged = model.judge(&samples, &Control::new());
        text += &doubts(&judged.map_err(|e| e.to_string())?);
    }
    text += &format!("The new model is in {}\n", out.display());
    // The model is saved, so it does not matter if nobody reads this.
    let _ = std::io::stdout().write_all(text.as_bytes());
    Ok(())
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
        }) => Ok(Sample {
            text,
            strokes,
            checked,
        }),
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
        if shown {
            let _ = writeln!(err, "\rlearning: done ");
        }
        learning.join()
    });
    learned
        .map_err(|_| "the learning stopped, this is a fault in Gargot: please report it")?
        .map_err(|e| what_to_do(&e))
}

/// The error, and how to go on.
fn what_to_do(e: &TrainError) -> String {
    let advice = match e {
        TrainError::TooLittle { .. } => {
            "Add more lines, or set \"checked\" to true where the text is surely right"
        }
        TrainError::NoGain => {
            "Check that every text belongs to its strokes and that the texts differ, or add more lines"
        }
        TrainError::Unreadable => "Add more lines that are written clearly",
        TrainError::Damaged => {
            "Check that all strokes have the same unit and that no number is far too large"
        }
        _ => return e.to_string(),
    };
    format!("{e}\n{advice}")
}

fn summary(r: &Report) -> String {
    format!(
        "Lines used: {}\n\
         Lines to look at, their text may be wrong: {}\n\
         Lines left out, their text is wrong: {}\n\
         Rounds of learning: {}\n\
         Test words that can be read: {} of {}\n",
        r.used, r.ask, r.dropped, r.rounds, r.readable.passed, r.readable.tries
    )
}

/// The numbers of the samples that the new model would not learn from.
fn doubts(judged: &[Judgement]) -> String {
    let list = |wanted: fn(&Verdict) -> bool| {
        let numbers = (1..).zip(judged).filter(|(_, j)| wanted(&j.verdict));
        let numbers: Vec<String> = numbers.map(|(i, _): (usize, _)| i.to_string()).collect();
        numbers.join(", ")
    };
    let wrong = list(|v| matches!(v, Verdict::Ask | Verdict::Drop));
    let useless = list(|v| matches!(v, Verdict::Skip(_)));
    let mut out = String::new();
    if !wrong.is_empty() {
        out += &format!(
            "With the new model the text seems wrong in these samples in the file: {wrong}\n\
             Correct the text, or set \"checked\" to true if it is right\n"
        );
    }
    if !useless.is_empty() {
        out += &format!(
            "Nothing can be learned from these samples in the file: {useless}\n\
             They have too few letters, letters the model does not know, no ink or too much ink\n"
        );
    }
    out
}

/// An error when there is something at `out`, or no folder for it.
fn check_free(out: &Path) -> Result<(), String> {
    // Also a link that leads nowhere is something.
    if out.symlink_metadata().is_ok() {
        return Err(exists(out));
    }
    let folder = out.parent().filter(|p| !p.as_os_str().is_empty());
    if folder.is_some_and(|folder| !folder.is_dir()) {
        return Err(format!(
            "the folder of {} does not exist: make it first",
            out.display()
        ));
    }
    Ok(())
}

fn exists(out: &Path) -> String {
    format!(
        "{} exists already and is not overwritten: choose another name",
        out.display()
    )
}

/// Writes a new file, never over another one.
fn save(out: &Path, bytes: &[u8]) -> Result<(), String> {
    let new = OpenOptions::new().write(true).create_new(true).open(out);
    let mut file = new.map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => exists(out),
        _ => format!("cannot write {}: {e}", out.display()),
    })?;
    file.write_all(bytes).map_err(|e| {
        // A part of a model is of no use.
        let _ = std::fs::remove_file(out);
        format!("cannot write {}: {e}", out.display())
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use gargot::Readable;
    use gargot::train::Skip;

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
        let expected = Sample {
            text: "abca".into(),
            strokes: vec![vec![[0.0, 0.0], [1.5, 2.0]]],
            checked: false,
        };
        assert_eq!(found, [expected]);
        let checked = parse(br#"[{ "text": "a", "strokes": [], "checked": true }]"#).unwrap();
        assert!(checked[0].checked);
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
        assert!(save(&out, b"new").unwrap_err().contains("exists already"));
        assert_eq!(std::fs::read(&out).unwrap(), b"mine");
        let new = folder.0.join("new.fchw");
        save(&new, b"new").unwrap();
        assert_eq!(std::fs::read(&new).unwrap(), b"new");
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
    fn the_result_is_told_with_numbers_of_samples() {
        let report = Report {
            used: 60,
            ask: 1,
            dropped: 2,
            rounds: 30,
            before: 1.0,
            after: 0.5,
            readable: Readable {
                passed: 62,
                tries: 80,
            },
        };
        let expected = "Lines used: 60\n\
            Lines to look at, their text may be wrong: 1\n\
            Lines left out, their text is wrong: 2\n\
            Rounds of learning: 30\n\
            Test words that can be read: 62 of 80\n";
        assert_eq!(summary(&report), expected);

        let judged = |verdict| Judgement {
            score: 1.0,
            wrong: 1.0,
            verdict,
        };
        let skip = Skip::UnknownLetters("ü".into());
        let all = [
            Verdict::Use,
            Verdict::Ask,
            Verdict::Skip(skip),
            Verdict::Drop,
        ]
        .map(judged);
        let told = doubts(&all);
        assert!(told.contains("samples in the file: 2, 4\n"), "{told}");
        assert!(told.contains("samples in the file: 3\n"), "{told}");
        // Not even a letter of a text.
        assert!(!told.contains('ü'), "{told}");
        assert_eq!(doubts(&all[..1]), "");
    }
}
