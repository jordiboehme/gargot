//! How large a model writes: marks and drawn signs are sized by it.

use std::ops::Range;

use crate::control::{Control, Stage};
use crate::model::Model;
use crate::net::Rng;
use crate::phrase::{Piece, write_many};
use crate::rounds::in_parallel;

/// Words with the letters that are measured, as people write them.
pub(crate) const WORDS: [&str; 40] = [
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
/// Learning writes the words in rounds of its own, so with other seeds. It
/// keeps the weights whose words can be read, and with the same seeds the
/// number at the end would only be about those it has chosen.
#[cfg(feature = "train")]
const ROUNDS_OF_LEARNING: Range<usize> = ROUNDS..2 * ROUNDS;
/// How many words are written at most.
pub(crate) const MOST_WORDS: usize = ROUNDS * WORDS.len();
/// How many words are written side by side.
const TOGETHER: usize = 4;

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

impl Readable {
    fn of(words: &[Found]) -> Readable {
        Readable {
            passed: words.iter().filter(|word| word.passed).count(),
            tries: words.len(),
        }
    }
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
        self.measure(threads, control.whole(MOST_WORDS))
    }

    /// The same as a stage of `MOST_WORDS` steps.
    pub(crate) fn measure(
        self,
        threads: usize,
        stage: Stage,
    ) -> Result<(Model, Readable), MeasureError> {
        let mut all: Vec<Found> = Vec::new();
        let (mut capitals, mut small) = (Vec::new(), Vec::new());
        for round in 0..ROUNDS {
            let new = write_words(&self, &words(round..round + 1), threads, &stage);
            for word in new.ok_or(MeasureError::Cancelled)? {
                capitals.extend(&word.capitals);
                small.extend(&word.small);
                all.push(word);
            }
            if capitals.len().min(small.len()) >= ENOUGH {
                break;
            }
        }
        stage.finish();
        let (cap, x) = heights(capitals, small).ok_or(MeasureError::Unreadable)?;
        let readable = Readable::of(&all);
        Ok((self.with_heights(cap, x), readable))
    }

    /// How many of `MOST_WORDS` words can be read, for a model that is still
    /// learning. They are always the same ones, as steps of `stage`. `None`
    /// when it was cancelled.
    #[cfg(feature = "train")]
    pub(crate) fn count_readable(&self, threads: usize, stage: &Stage) -> Option<Readable> {
        let found = write_words(self, &words(ROUNDS_OF_LEARNING), threads, stage)?;
        Some(Readable::of(&found))
    }
}

/// The words of these rounds, each with a seed that no other word of any round
/// has. All are written after the same words, and with the same seed one bad
/// start would spoil all of them.
fn words(rounds: Range<usize>) -> Vec<(&'static str, u64)> {
    let word = |round: usize, place: usize| {
        let seed = Rng::derive(round as u64, place as u64);
        (WORDS[place], seed)
    };
    rounds
        .flat_map(|round| (0..WORDS.len()).map(move |place| word(round, place)))
        .collect()
}

/// Writes words with their seeds on so many threads and measures them. Each
/// word is a step. `None` when it was cancelled.
fn write_words(
    m: &Model,
    words: &[(&str, u64)],
    threads: usize,
    stage: &Stage,
) -> Option<Vec<Found>> {
    let groups: Vec<_> = words.chunks(TOGETHER).collect();
    let some = |i: usize| {
        let found = measure_words(m, groups[i], stage.control)?;
        stage.add(groups[i].len());
        Some(found)
    };
    let all = in_parallel(0..groups.len(), threads, &some);
    let all: Option<Vec<_>> = all.into_iter().collect();
    Some(all?.into_iter().flatten().collect())
}

/// The heights of the letters in a word.
#[derive(Default)]
struct Found {
    capitals: Vec<f64>,
    small: Vec<f64>,
    passed: bool,
}

/// Writes words with their seeds side by side and measures their letters.
/// `None` when `control` was cancelled.
fn measure_words(m: &Model, words: &[(&str, u64)], control: &Control) -> Option<Vec<Found>> {
    let number = |c| m.alphabet().iter().position(|a| *a == c);
    // A text the model cannot write is empty here, and has no letters.
    let text = |word: &str| word.chars().map(number).collect::<Option<Vec<usize>>>();
    let texts: Vec<Vec<usize>> = words
        .iter()
        .map(|w| text(w.0).unwrap_or_default())
        .collect();
    let each: Vec<&[usize]> = texts.iter().map(Vec::as_slice).collect();
    let seeds: Vec<u64> = words.iter().map(|w| w.1).collect();
    let pieces = write_many(m, &each, 1.3, &seeds, &control.stop)?;
    let all = words.iter().zip(&pieces);
    Some(
        all.map(|((word, _), piece)| measure(word, piece, m.pass()))
            .collect(),
    )
}

/// Measures the letters of a word, if it can be read. A letter counts only
/// when it was read where it was written.
fn measure(word: &str, piece: &Piece, limit: f32) -> Found {
    let mut found = Found::default();
    if piece.score >= limit || piece.read_at.is_empty() {
        return found;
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
    found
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
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::testing::{real_model, tiny, tiny_with};

    #[test]
    fn the_limit_decides_what_is_measured() {
        let piece = Piece {
            strokes: Default::default(),
            read_at: vec![Default::default()],
            beside: Vec::new(),
            score: 0.3,
        };
        assert!(measure("a", &piece, 0.4).passed);
        assert!(!measure("a", &piece, 0.15).passed);
    }

    #[test]
    fn every_word_of_every_round_has_its_own_seed() {
        let all = words(0..ROUNDS);
        assert_eq!(all.len(), MOST_WORDS);
        let seeds: std::collections::HashSet<u64> = all.iter().map(|w| w.1).collect();
        assert_eq!(seeds.len(), MOST_WORDS);
    }

    /// The number at the end is about words nothing was chosen by.
    #[cfg(feature = "train")]
    #[test]
    fn learning_writes_the_words_with_other_seeds_than_the_last_check() {
        let [learning, check] = [ROUNDS_OF_LEARNING, 0..ROUNDS].map(words);
        assert_eq!(learning.len(), MOST_WORDS);
        let seeds: std::collections::HashSet<u64> =
            learning.iter().chain(&check).map(|w| w.1).collect();
        assert_eq!(seeds.len(), 2 * MOST_WORDS);
    }

    /// The tiny model with letters for the word "mix", which is written once
    /// in each round.
    #[cfg(feature = "train")]
    #[test]
    fn learning_counts_the_words_that_pass_the_limit() {
        for (limit, passed) in [(f32::MAX, ROUNDS), (0.0, 0)] {
            let control = Control::new();
            let m = tiny_with(" mix.", limit);
            let found = m.count_readable(2, &control.whole(MOST_WORDS));
            let expected = Readable {
                passed,
                tries: MOST_WORDS,
            };
            assert_eq!(found, Some(expected));
            assert_eq!(control.progress(), 1.0);
        }
    }

    /// A limit that half of the words "mix" with these seeds pass.
    fn middle_score(seeds: &[u64]) -> f32 {
        let texts: Vec<&[usize]> = seeds.iter().map(|_| &[1, 2, 3][..]).collect();
        let never = AtomicBool::new(false);
        let tries = write_many(&tiny(), &texts, 1.3, seeds, &never).unwrap();
        let mut scores: Vec<f32> = tries.iter().map(|t| t.score).collect();
        scores.sort_by(f32::total_cmp);
        let half = scores.len() / 2;
        scores[half - 1].midpoint(scores[half])
    }

    #[test]
    fn the_number_of_threads_changes_no_word() {
        let words: Vec<(&str, u64)> = (0..30).map(|seed| ("mix", seed)).collect();
        let limit = middle_score(&(0..30).collect::<Vec<_>>());
        let write = |threads| {
            let m = tiny_with(" mix.", limit);
            let all = write_words(&m, &words, threads, &Control::new().whole(30));
            let all = all.unwrap().into_iter();
            all.map(|w| (w.passed, w.small)).collect::<Vec<_>>()
        };
        let expected = write(1);
        let passed = expected.iter().filter(|w| w.0).count();
        assert_eq!(passed, 15);
        for threads in [2, 3, 8] {
            assert_eq!(write(threads), expected, "{threads}");
        }
    }

    /// Each thread can only end the words it is at.
    #[test]
    fn writing_words_can_be_cancelled_in_between() {
        let words: Vec<(&str, u64)> = (0..400).map(|seed| ("mix", seed)).collect();
        let control = Control::new();
        control.cancel_at.store(40, Ordering::Relaxed);
        let m = tiny_with(" mix.", 1.0);
        assert!(write_words(&m, &words, 2, &control.whole(400)).is_none());
        let late = control.late.load(Ordering::Relaxed);
        assert!(late <= 1, "{late}");
        assert!(control.progress() < 0.2, "{}", control.progress());
    }

    /// Which tries can be read depends on their seeds.
    #[test]
    fn each_word_is_written_with_its_own_seed() {
        let m = tiny();
        let text = [1, 2, 3];
        let seeds: Vec<u64> = (0..6).collect();
        let never = AtomicBool::new(false);
        let alone = |seed: &u64| write_many(&m, &[&text], 1.3, &[*seed], &never).unwrap()[0].score;
        let scores: Vec<f32> = seeds.iter().map(alone).collect();
        let mut sorted = scores.clone();
        sorted.sort_by(f32::total_cmp);
        let limit = sorted[2].midpoint(sorted[3]);
        let expected: Vec<bool> = scores.iter().map(|score| *score < limit).collect();
        assert_eq!(expected.iter().filter(|e| **e).count(), 3, "{scores:?}");

        let words: Vec<(&str, u64)> = seeds.iter().map(|seed| ("abc", *seed)).collect();
        let m = tiny_with(" abc.", limit);
        let found = measure_words(&m, &words, &Control::new()).unwrap();
        let passed: Vec<bool> = found.iter().map(|word| word.passed).collect();
        assert_eq!(passed, expected, "{scores:?}");
    }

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
        // The number of threads changes nothing.
        let again = Model::from_bytes(&mine.to_bytes()).unwrap();
        let (again, same) = again.measure(3, Control::new().whole(MOST_WORDS)).unwrap();
        assert_eq!((again.to_bytes(), same), (mine.to_bytes(), readable));
        assert_eq!(control.progress(), 1.0);
        for (found, expected) in [
            (mine.header().cap_height, m.header().cap_height),
            (mine.header().x_height, m.header().x_height),
        ] {
            assert!((found / expected - 1.0).abs() < 0.08, "{found} {expected}");
        }
    }
}
