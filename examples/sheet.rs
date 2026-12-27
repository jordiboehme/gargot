//! Measures a handwriting model, or writes the sample sheet with it. The
//! model file is not in the repository.
//!
//! `cargo run --release --features tools --example sheet -- measure MODEL`
//! or `... -- import MODEL WRITER.pth OUT.fchw` for a model of your own from
//! Ductus, or `... -- sheet MODEL OUT.svg SEED [LANGUAGE...]`, or
//! `... -- speed MODEL THREADS` for the time a line takes

use gargot::{Control, Model, tools};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["measure", model] => {
            let m = Model::from_bytes(&std::fs::read(model)?)?;
            let (m, readable) = m.measured(&Control::new())?;
            let (cap, x) = m.heights();
            println!("--cap-height {cap:.1} --x-height {x:.1}");
            println!("{} of {} words can be read", readable.passed, readable.tries);
            Ok(())
        }
        ["import", model, writer, out] => {
            let m = Model::from_bytes(&std::fs::read(model)?)?;
            let mine = m.with_writer("mine", &std::fs::read(writer)?)?;
            let (mine, readable) = mine.measured(&Control::new())?;
            std::fs::write(out, mine.to_bytes())?;
            println!("{} of {} words can be read", readable.passed, readable.tries);
            Ok(())
        }
        ["sheet", model, out, seed, ref languages @ ..] => {
            let m = Model::from_bytes(&std::fs::read(model)?)?;
            let sentences = include_str!("../tests/sentences.txt");
            let sheet = tools::sheet(&m, sentences, seed.parse()?, languages);
            std::fs::write(out, sheet.svg)?;
            println!("{}", sheet.summary);
            Ok(())
        }
        ["speed", model, threads] => {
            let m = Model::from_bytes(&std::fs::read(model)?)?;
            let sentences = include_str!("../tests/sentences.txt");
            println!("{}", tools::speed(&m, sentences, threads.parse()?, 2));
            Ok(())
        }
        _ => {
            Err("usage: sheet measure MODEL | import MODEL WRITER.pth OUT.fchw | sheet MODEL OUT.svg SEED [LANGUAGE...] | speed MODEL THREADS".into())
        }
    }
}
