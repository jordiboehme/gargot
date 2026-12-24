//! How large a model writes: marks and drawn signs are sized by it.

use std::sync::atomic::Ordering;

use crate::control::Control;
use crate::line::in_parallel;
use crate::model::Model;
use crate::phrase::write;
use crate::reader::PASS;

/// Words with the letters that are measured, as people write them.
const WORDS: [&str; 40] = [
    "Hello", "Time", "Every", "Life", "Index", "Fun", "Hand", "Tax", "Eleven", "Lemon", "Iron",
    "Five", "Home", "Taxi", "Extra", "Linen", "Inn", "Fox", "Human", "Tunnel", "Exam", "Lunar",
    "Item", "Famous", "Heaven", "Twin", "Enough", "Lawn", "Ivory", "Forum", "number", "summer",
    "window", "maximum", "sun", "mix", "view", "raven", "owner", "venue",
];
const CAPITALS: &str = "HETLIF";
const SMALL: &str = "xnumvw";

/// How often all words are written at most, and how many letters of each
/// kind are enough to stop after a round. The heights of the Ductus model
/// stay within a few percent from 30 capitals on; with 18 they are 20 % off.
const ROUNDS: usize = 4;
const ENOUGH: usize = 30;

/// A letter height is the median of at least this many letters.
const FEWEST: usize = 5;
/// The height of an x in cap heights, for a model with only one of both.
const X_TO_CAP: f64 = 0.51;

/// How well the test words of [`Model::measured`] could be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Readable {
    /// How many tries could be read.
    pub passed: usize,
    /// How many words were written.
    pub tries: usize,
}

/// Why a model has no letter heights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum MeasureError {
    /// [`Control::cancel`] was called.
    #[error("the check was cancelled")]
    Cancelled,
    /// Too few letters could be read to measure them.
    #[error("the words this model writes cannot be read")]
    Unreadable,
}

impl Model {
    /// The model with its letter heights, from words it writes now. Do this
    /// once for a model made from a Ductus file, and save it afterwards.
    pub fn measured(self, control: &Control) -> Result<(Model, Readable), MeasureError> {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        control.start(ROUNDS * WORDS.len());
        let mut found = Found::default();
        let mut readable = Readable {
            passed: 0,
            tries: 0,
        };
        for round in 0..ROUNDS {
            let one = |i: usize| {
                let found = measure_word(&self, WORDS[i], round as u64, control);
                control.add(1);
                found
            };
            for word in in_parallel(0..WORDS.len(), threads, &one) {
                let word = word.ok_or(MeasureError::Cancelled)?;
                readable.tries += 1;
                readable.passed += usize::from(word.passed);
                found.capitals.extend(word.capitals);
                found.small.extend(word.small);
            }
            if found.capitals.len().min(found.small.len()) >= ENOUGH {
                break;
            }
        }
        control.finish();
        let (cap, x) = heights(found.capitals, found.small).ok_or(MeasureError::Unreadable)?;
        Ok((self.with_heights(cap, x), readable))
    }
}

/// The heights of the letters in a word.
#[derive(Default)]
struct Found {
    capitals: Vec<f64>,
    small: Vec<f64>,
    passed: bool,
}

/// Writes a word and measures its letters, if it can be read. A letter
/// counts only when it was read where it was written. `None` when `control`
/// was cancelled.
fn measure_word(m: &Model, word: &str, seed: u64, control: &Control) -> Option<Found> {
    if control.stop.load(Ordering::Relaxed) {
        return None;
    }
    let mut found = Found::default();
    let number = |c| m.alphabet().iter().position(|a| *a == c);
    let text = word.chars().map(number).collect::<Option<Vec<usize>>>();
    let piece = write(m, &text.unwrap_or_default(), 1.3, seed, &control.stop)?;
    // A text the model cannot write is empty here, and has no letters.
    if piece.score >= PASS || piece.read_at.is_empty() {
        return Some(found);
    }
    found.passed = true;
    for (i, c) in word.chars().enumerate() {
        let list = match c {
            c if CAPITALS.contains(c) => &mut found.capitals,
            c if SMALL.contains(c) => &mut found.small,
            _ => continue,
        };
        let ys = piece.strokes.0.iter().flatten().filter(|p| p.1 == i);
        let (top, bottom) = ys.fold((f64::MAX, f64::MIN), |(lo, hi), (p, _)| {
            (lo.min(p.y), hi.max(p.y))
        });
        // The reader read it in its own ink.
        if (top..=bottom).contains(&piece.read_at[i].y) {
            list.push(bottom - top);
        }
    }
    Some(found)
}

/// The heights of a capital and of an x from what was measured.
fn heights(capitals: Vec<f64>, small: Vec<f64>) -> Option<(f64, f64)> {
    let middle = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let middle = v.get(v.len() / 2).copied();
        middle.filter(|h| v.len() >= FEWEST && *h > 0.0)
    };
    match (middle(capitals), middle(small)) {
        (Some(cap), Some(x)) => Some((cap, x)),
        (Some(cap), None) => Some((cap, cap * X_TO_CAP)),
        (None, Some(x)) => Some((x / X_TO_CAP, x)),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{real_model, tiny};

    #[test]
    fn the_heights_are_the_middle_values() {
        let found = heights(vec![9.0, 270.0, 260.0, 999.0, 280.0], vec![140.0; 5]);
        assert_eq!(found, Some((270.0, 140.0)));
    }

    #[test]
    fn a_missing_height_comes_from_the_other() {
        let few = vec![500.0; FEWEST - 1];
        let (cap, x) = heights(vec![200.0; 5], few.clone()).unwrap();
        assert_eq!((cap, x), (200.0, 200.0 * X_TO_CAP));
        let (cap, x) = heights(few.clone(), vec![102.0; 5]).unwrap();
        assert!((cap - 200.0).abs() < 1e-9 && x == 102.0);
        assert_eq!(heights(few.clone(), few), None);
        // Strokes without a height say nothing.
        assert_eq!(heights(vec![0.0; 5], vec![0.0; 5]), None);
    }

    #[test]
    fn a_model_nobody_can_read_says_so() {
        let found = tiny().measured(&Control::new());
        assert_eq!(found.err(), Some(MeasureError::Unreadable));
    }

    #[test]
    fn measuring_can_be_cancelled() {
        let control = Control::new();
        control.cancel();
        let found = tiny().measured(&control);
        assert_eq!(found.err(), Some(MeasureError::Cancelled));
    }

    #[test]
    #[ignore = "needs the real model"]
    fn the_real_model_gets_its_heights_again() {
        let (m, folder) = real_model();
        let writer = std::fs::read(folder.join("pretrained_model.pth")).unwrap();
        let control = Control::new();
        let (mine, readable) = m
            .with_writer("mine", &writer)
            .unwrap()
            .measured(&control)
            .unwrap();
        println!("{readable:?} {:?}", mine.header());
        assert_eq!(control.progress(), 1.0);
        for (found, expected) in [
            (mine.header().cap_height, m.header().cap_height),
            (mine.header().x_height, m.header().x_height),
        ] {
            assert!((found / expected - 1.0).abs() < 0.08, "{found} {expected}");
        }
    }
}
