//! Which lines have the right text: the reader scores the ink of each line
//! against its own text and against wrong ones.

use std::sync::atomic::AtomicBool;

use super::sample::{Prepared, Scale, prepare_all};
use super::{LearnOptions, Sample, Skip, TrainError};
use crate::control::{Control, Stage};
use crate::measure::WORDS;
use crate::model::Model;
use crate::phrase::numbers;
use crate::reader::{log_probs, score_until};
use crate::rounds::in_parallel;
use crate::writer::{Ink, InkPoint};

/// Against how many wrong texts each line is read.
const WRONG: usize = 24;
/// How many lines go through the reader side by side.
const TOGETHER: usize = 4;

/// What to do with a sample.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Verdict {
    /// The text is right, or [checked](Sample::checked): learn from it.
    Use,
    /// It may be right: a person should look at it.
    Ask,
    /// The text does not belong to the ink.
    Drop,
    /// It cannot be learned from at all.
    Skip(Skip),
}

/// How one sample reads. Lower numbers are better. They can only be compared
/// when all samples of the call have the same unit.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Judgement {
    /// The CTC loss per letter of the text. Infinite when the ink cannot
    /// hold the text, and for a skipped sample.
    pub score: f32,
    /// The lowest loss per letter among the wrong texts. Infinite when there
    /// was none, for a skipped sample, and when the text has more letters than
    /// the ink has points.
    pub wrong: f32,
    /// What to do with the sample.
    pub verdict: Verdict,
}

/// When a text counts as right.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Limits {
    /// The score is below this.
    score: f32,
    /// The score is below this share of the best wrong one.
    share: f32,
}

impl Limits {
    /// For a reader that has not learned from this person.
    pub(crate) const FIRST: Limits = Limits {
        score: 2.0,
        share: 0.7,
    };
    /// For a reader that has learned from this person.
    pub(crate) const AGAIN: Limits = Limits {
        score: 1.0,
        share: 0.4,
    };

    fn verdict(self, score: f32, wrong: f32) -> Verdict {
        if !score.is_finite() || wrong <= score {
            Verdict::Drop
        } else if score < self.score && score < self.share * wrong {
            Verdict::Use
        } else {
            Verdict::Ask
        }
    }
}

/// Made-up texts of `words` with `space` between them, about `length` letters
/// long, one beginning with each word.
fn fillers(length: usize, words: &[Vec<usize>], space: &[usize]) -> Vec<Vec<usize>> {
    let longest = words.iter().map(Vec::len).max().unwrap_or(0);
    // In place: a copy for each word would take time with the square of the
    // length.
    let add = |text: &mut Vec<usize>, word: &[usize]| {
        #[cfg(test)]
        tests::count_work(space.len() + word.len());
        text.extend(space);
        text.extend(word);
    };
    let one = |first: usize| {
        let mut text = words[first].clone();
        let mut next = words.iter().cycle().skip(first + 1);
        // As long as even the longest word stays short of the length.
        while text.len() + space.len() + longest < length {
            add(&mut text, next.next()?);
        }
        // The last word is the one that comes nearest, if any does.
        let off = |word: &Option<&Vec<usize>>| {
            let more = word.map_or(0, |word| space.len() + word.len());
            (text.len() + more).abs_diff(length)
        };
        let any = std::iter::once(None).chain(words.iter().map(Some));
        if let Some(word) = any.min_by_key(off)? {
            add(&mut text, word);
        }
        Some(text)
    };
    (0..words.len()).filter_map(one).collect()
}

/// The texts `right` is compared with: up to `WRONG` different ones, from
/// `others` first and then from `fillers`, the nearest in length first.
fn wrong_texts<'a>(
    right: &[usize],
    others: &[&'a [usize]],
    fillers: &[&'a [usize]],
) -> Vec<&'a [usize]> {
    let mut wrong = Vec::new();
    for texts in [others, fillers] {
        let mut texts = texts.to_vec();
        texts.sort_by_key(|text| text.len().abs_diff(right.len()));
        for text in texts {
            if wrong.len() < WRONG && text != right && !wrong.contains(&text) {
                wrong.push(text);
            }
        }
    }
    wrong
}

/// The score of the text of a line and the best one of the wrong texts, which
/// come from `others` and from `words`. `None` when `stop` was set meanwhile.
fn judge_line(
    line: &Prepared,
    log_probs: &[Vec<f32>],
    others: &[&[usize]],
    words: &[Vec<usize>],
    space: &[usize],
    stop: &AtomicBool,
) -> Option<(f32, f32)> {
    let right = &line.text[..];
    // Each letter needs a point of its own. A text can be very long.
    let fits = |text: &[usize]| text.len() <= log_probs.len();
    let read = |text: &[usize]| {
        if !fits(text) {
            return Some(f32::INFINITY);
        }
        #[cfg(test)]
        tests::count_work(text.len() * log_probs.len());
        score_until(log_probs, text, stop)
    };
    if !fits(right) {
        return Some((f32::INFINITY, f32::INFINITY));
    }
    let own = read(right)?;
    let fillers = fillers(right.len(), words, space);
    let fillers: Vec<&[usize]> = fillers.iter().map(Vec::as_slice).collect();
    let wrong = wrong_texts(right, others, &fillers);
    let mut scores = wrong.into_iter().map(read);
    let wrong = scores.try_fold(f32::INFINITY, |best, score| Some(best.min(score?)))?;
    Some((own, wrong))
}

/// The line as the reader takes it, with its steps on `scale`.
fn ink(line: &Prepared, scale: &Scale) -> Ink {
    let point = |p: &[f32; 3]| InkPoint {
        dx: p[0],
        dy: p[1],
        lift: p[2] > 0.5,
        letter: 0,
    };
    Ink {
        points: scale.normal(line).iter().map(point).collect(),
    }
}

/// What judges lines: [`judge_lines`].
pub(crate) type Look<'a> = dyn Fn(&Model, &[&Prepared], &Scale, Limits, usize, Stage) -> Result<Vec<Judgement>, TrainError>
    + 'a;

/// Judges each line on `scale` with the reader of `m`, against the texts of
/// the other lines. `stage` has one step for each line.
pub(crate) fn judge_lines(
    m: &Model,
    lines: &[&Prepared],
    scale: &Scale,
    limits: Limits,
    threads: usize,
    stage: Stage,
) -> Result<Vec<Judgement>, TrainError> {
    if stage.control.is_cancelled() {
        return Err(TrainError::Cancelled);
    }
    let texts: Vec<&[usize]> = lines.iter().map(|line| &line.text[..]).collect();
    // Words the model cannot write are left out.
    let words: Vec<Vec<usize>> = WORDS.iter().filter_map(|w| numbers(m, w)).collect();
    let space = numbers(m, " ").unwrap_or_default();
    let judge_group = |i: usize| {
        let range = i * TOGETHER..lines.len().min((i + 1) * TOGETHER);
        let inks: Vec<Ink> = lines[range.clone()]
            .iter()
            .map(|line| ink(line, scale))
            .collect();
        let inks: Vec<&Ink> = inks.iter().collect();
        let all = log_probs(m, &inks, &stage.control.stop)?;
        let judge = |(line, log_probs): (&&Prepared, Vec<Vec<f32>>)| {
            let stop = &stage.control.stop;
            let (own, wrong) = judge_line(line, &log_probs, &texts, &words, &space, stop)?;
            stage.add(1);
            Some(Judgement {
                score: own,
                wrong,
                verdict: if line.checked && own.is_finite() {
                    Verdict::Use
                } else {
                    limits.verdict(own, wrong)
                },
            })
        };
        lines[range]
            .iter()
            .zip(all)
            .map(judge)
            .collect::<Option<Vec<_>>>()
    };
    let groups = lines.len().div_ceil(TOGETHER);
    let all: Option<Vec<_>> = in_parallel(0..groups, threads, &judge_group)
        .into_iter()
        .collect();
    let all = all.ok_or(TrainError::Cancelled)?;
    stage.finish();
    Ok(all.concat())
}

impl Model {
    /// Says for each sample whether its text is what the ink says, in the
    /// order of the samples. All samples of one call must have the same unit,
    /// as they are brought to one size together. Of the `options` only the
    /// threads count. It can take a while; `control` tells another thread how
    /// far it is, and stops it.
    pub fn judge(
        &self,
        samples: &[Sample],
        options: &LearnOptions,
        control: &Control,
    ) -> Result<Vec<Judgement>, TrainError> {
        self.judge_with(samples, options, control, &judge_lines)
    }

    fn judge_with(
        &self,
        samples: &[Sample],
        options: &LearnOptions,
        control: &Control,
        look: &Look,
    ) -> Result<Vec<Judgement>, TrainError> {
        let prepared = prepare_all(self, samples);
        let lines: Vec<&Prepared> = prepared.iter().flatten().collect();
        // The unit of the strokes is unknown, so not the scale of the model.
        let scale = Scale::of(&lines);
        let stage = control.whole(lines.len());
        let threads = options.thread_count();
        let judged = look(self, &lines, &scale, Limits::FIRST, threads, stage)?;
        let mut judged = judged.into_iter();
        let in_place = prepared.into_iter().map(|line| match line {
            Ok(_) => judged.next().expect("one for each line"),
            Err(skip) => Judgement {
                score: f32::INFINITY,
                wrong: f32::INFINITY,
                verdict: Verdict::Skip(skip),
            },
        });
        Ok(in_place.collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::line::Options;
    use crate::reader::{read_as, score};
    use crate::testing::{real_model, tiny};
    use crate::train::sample::prepare;
    use crate::train::testing::points_until_finished;

    thread_local! {
        /// How many letters were copied, or read at a point.
        static WORK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    pub(super) fn count_work(more: usize) {
        WORK.set(WORK.get() + more);
    }

    fn sample(text: &str, points: usize) -> Sample {
        let at = |i: usize| [i as f64, (i % 7) as f64];
        Sample {
            text: text.into(),
            strokes: vec![(0..points).map(at).collect()],
            checked: false,
        }
    }

    fn judge(samples: &[Sample]) -> Vec<Judgement> {
        let control = Control::new();
        let found = tiny()
            .judge(samples, &LearnOptions::default(), &control)
            .unwrap();
        assert_eq!(control.progress(), 1.0);
        found
    }

    #[test]
    fn verdicts_follow_the_limits() {
        for (score, wrong, verdict) in [
            (0.5, 7.0, Verdict::Use),
            (1.9, 2.0, Verdict::Ask),
            (3.0, 7.0, Verdict::Ask),
            (5.0, 4.0, Verdict::Drop),
            (4.0, 4.0, Verdict::Drop),
            (f32::INFINITY, 4.0, Verdict::Drop),
            (f32::INFINITY, f32::INFINITY, Verdict::Drop),
            (f32::NAN, 4.0, Verdict::Drop),
            (0.5, f32::INFINITY, Verdict::Use),
        ] {
            let found = Limits::FIRST.verdict(score, wrong);
            assert_eq!(found, verdict, "{score} {wrong}");
        }
    }

    #[test]
    fn the_second_look_is_stricter() {
        for (score, wrong, verdict) in [
            (0.9, 7.0, Verdict::Use),
            (1.1, 7.0, Verdict::Ask),
            (0.9, 2.0, Verdict::Ask),
        ] {
            assert_eq!(Limits::AGAIN.verdict(score, wrong), verdict);
            assert_eq!(Limits::FIRST.verdict(score, wrong), Verdict::Use);
        }
    }

    #[test]
    fn wrong_texts_are_like_the_right_one() {
        // Texts of 1 to 40 letters, each twice, and the right one among them.
        let texts: Vec<Vec<usize>> = (1..=40).map(|n| vec![1; n]).collect();
        let others: Vec<&[usize]> = texts.iter().chain(&texts).map(Vec::as_slice).collect();
        let right = &texts[19][..];
        let words: [&[usize]; 1] = [&[2; 20]];
        let found = wrong_texts(right, &others, &words);
        let mut lengths: Vec<usize> = found.iter().map(|t| t.len()).collect();
        lengths.sort();
        let nearest: Vec<usize> = (8..20).chain(21..33).collect();
        assert_eq!(lengths, nearest);
        assert!(found.iter().all(|t| t[0] == 1));
    }

    #[test]
    fn fillers_fill_up_when_other_texts_are_few() {
        let words: Vec<Vec<usize>> = (1..=30).map(|n| vec![2; n]).collect();
        let words: Vec<&[usize]> = words.iter().map(Vec::as_slice).collect();
        let others: [&[usize]; 3] = [&[1; 50], &[3; 5], &[2; 4]];
        let found = wrong_texts(&[3; 5], &others, &words);
        assert_eq!(found.len(), WRONG);
        assert_eq!(found[..2], [&[2; 4][..], &[1; 50]]);
        // The filler that is one of the other texts counts once.
        assert_eq!(found.iter().filter(|t| **t == [2; 4]).count(), 1);
        assert_eq!(found[2], [2; 5]);
        assert!(!found.contains(&&[3; 5][..]));
    }

    /// The words and the space of `measure.rs`, each letter as its code.
    fn some_words() -> (Vec<Vec<usize>>, Vec<usize>) {
        let code = |text: &str| text.chars().map(|c| c as usize).collect();
        (WORDS.iter().map(|w| code(w)).collect(), code(" "))
    }

    /// What a line of `length` letters is compared with when there is only
    /// one other text.
    fn filled_up(length: usize) -> Vec<Vec<usize>> {
        let (words, space) = some_words();
        let fillers = fillers(length, &words, &space);
        let fillers: Vec<&[usize]> = fillers.iter().map(Vec::as_slice).collect();
        let right = vec![1; length];
        let other: [&[usize]; 2] = [&right, &[2; 9]];
        let found = wrong_texts(&right, &other, &fillers);
        assert_eq!(found.len(), WRONG);
        assert_eq!(found[0], [2; 9]);
        for (i, text) in found.iter().enumerate() {
            assert!(*text != right && !found[..i].contains(text), "{text:?}");
        }
        found[1..].iter().map(|t| t.to_vec()).collect()
    }

    #[test]
    fn fillers_are_as_long_as_the_line() {
        for length in [12, 30, 75] {
            for text in filled_up(length) {
                assert!(text.len().abs_diff(length) <= 2, "{length}: {}", text.len());
            }
        }
    }

    #[test]
    fn a_very_short_text_gets_single_words() {
        let space = ' ' as usize;
        for length in [0, 4] {
            for text in filled_up(length) {
                assert!((3..=5).contains(&text.len()), "{length}: {}", text.len());
                assert!(!text.contains(&space));
            }
        }
    }

    #[test]
    fn fillers_are_words_with_spaces_between_them() {
        let (words, space) = some_words();
        let all = fillers(30, &words, &space);
        assert_eq!(all.len(), words.len());
        for filler in &all {
            let mut parts = filler.split(|c| *c == space[0]);
            assert!(parts.all(|p| words.iter().any(|w| w == p)), "{filler:?}");
        }
        assert_eq!(all, fillers(30, &words, &space));
        assert!(fillers(30, &[], &space).is_empty());
    }

    #[test]
    fn every_line_is_read_against_the_other_texts() {
        let m = tiny();
        let samples = [
            sample("abca", 40),
            sample("cab.", 90),
            sample("bbbbbb", 70),
            sample("a.a.a", 60),
            sample("ccab", 30),
            sample("abab abab", 120),
        ];
        let found = judge(&samples);
        assert_eq!(found.len(), samples.len());
        // All lines of a call have one scale.
        let lines: Vec<_> = samples.iter().map(|s| prepare(&m, s).unwrap()).collect();
        let scale = Scale::of(&lines.iter().collect::<Vec<_>>());
        for (i, (line, found)) in lines.iter().zip(&found).enumerate() {
            let ink = ink(line, &scale);
            let texts: Vec<Vec<usize>> = lines.iter().map(|l| l.text.clone()).collect();
            let mut scores = read_as(&m, &ink, &texts, &Control::new().stop).unwrap();
            let own = scores.remove(i);
            let best = scores.into_iter().fold(f32::INFINITY, f32::min);
            assert_eq!((found.score, found.wrong), (own, best), "{i}");
            assert_eq!(found.verdict, Limits::FIRST.verdict(own, best), "{i}");
        }
    }

    #[test]
    fn skipped_samples_keep_their_place() {
        let samples = [sample("ab", 40), sample("abca", 40), sample("abca", 0)];
        let found = judge(&samples);
        let skip = |skip| Judgement {
            score: f32::INFINITY,
            wrong: f32::INFINITY,
            verdict: Verdict::Skip(skip),
        };
        assert_eq!(found[0], skip(Skip::TooShort));
        assert_eq!(found[2], skip(Skip::NoInk));
        assert!(found[1].score.is_finite());
    }

    #[test]
    fn a_line_that_jumps_changes_nothing_for_the_others() {
        let text = |i: usize| ["abca", "cab.", "bbbbbb", "a.a.a"][i % 4];
        let samples: Vec<Sample> = (0..60).map(|i| sample(text(i), 40 + i)).collect();
        let alone = judge(&samples);
        for far in [3e4, 1e5, 1e20] {
            let mut bad = Sample {
                checked: true,
                ..sample("abab abab", 90)
            };
            bad.strokes[0][89][0] = far;
            let mut found = judge(&[&samples[..30], &[bad], &samples[30..]].concat());
            assert_eq!(found.remove(30).verdict, Verdict::Skip(Skip::Jumps));
            assert_eq!(found, alone, "{far}");
        }
    }

    /// Counted and not timed. Making the texts it is compared with would copy
    /// far more letters than the line has.
    #[test]
    fn a_text_too_long_for_its_points_makes_no_work() {
        let m = tiny();
        let long = "abcab ".repeat(20_000);
        let samples = [sample(&long, 60), sample("cab.", 60)];
        let lines: Vec<_> = samples.iter().map(|s| prepare(&m, s).unwrap()).collect();
        let lines: Vec<&Prepared> = lines.iter().collect();
        let scale = Scale::of(&lines);
        let control = Control::new();
        let judge = |i: usize| {
            let line = lines[i];
            let ink = ink(line, &scale);
            let log_probs = log_probs(&m, &[&ink], &control.stop).unwrap().remove(0);
            let texts: Vec<&[usize]> = lines.iter().map(|line| &line.text[..]).collect();
            let words = [vec![1, 2, 3], vec![3, 2]];
            WORK.set(0);
            let found = judge_line(line, &log_probs, &texts, &words, &[0], &control.stop);
            (found.unwrap(), WORK.get())
        };
        assert_eq!(judge(0), ((f32::INFINITY, f32::INFINITY), 0));
        // The other line is not read against the long text either.
        let ((own, wrong), work) = judge(1);
        assert!(own.is_finite() && wrong.is_finite());
        assert!(work < 100_000, "{work}");
    }

    #[test]
    fn fillers_grow_with_the_length_and_not_with_its_square() {
        let (words, space) = some_words();
        let work = |length| {
            WORK.set(0);
            fillers(length, &words, &space);
            WORK.get()
        };
        let (short, long) = (work(200), work(2000));
        assert!(short > 0 && long <= 11 * short, "{short} {long}");
    }

    /// 99 letters for 100 points: it just fits.
    #[test]
    fn reading_a_long_text_can_be_stopped_at_every_point() {
        let m = tiny();
        let line = prepare(&m, &sample("abca", 100)).unwrap();
        let ink = ink(&line, &Scale::of(&[&line]));
        let never = Control::new().stop;
        let log_probs = log_probs(&m, &[&ink], &never).unwrap().remove(0);
        let text = [1, 2, 3].repeat(33);
        let read = |stop: &AtomicBool| score_until(&log_probs, &text, stop).map(drop);
        assert_eq!(points_until_finished(read), log_probs.len());
        let whole = score_until(&log_probs, &text, &never).unwrap();
        assert_eq!(whole, score(&log_probs, &text));
    }

    #[test]
    fn a_line_with_fewer_points_than_letters_is_dropped() {
        let found = judge(&[sample("abcabc", 3), sample("cab.", 60)]);
        assert_eq!(found[0].score, f32::INFINITY);
        assert_eq!(found[0].verdict, Verdict::Drop);
    }

    #[test]
    fn a_checked_line_is_used_when_the_ink_can_hold_it() {
        let samples = [sample("abcabc", 60), sample("cab.", 60), sample("abca", 3)];
        let unsure = judge(&samples);
        assert!(unsure.iter().all(|j| j.verdict != Verdict::Use));
        let checked = |s: Sample| Sample { checked: true, ..s };
        let found = judge(&samples.map(checked));
        let verdicts = found.iter().map(|j| j.verdict.clone());
        let expected = [Verdict::Use, Verdict::Use, Verdict::Drop];
        assert_eq!(verdicts.collect::<Vec<_>>(), expected);
        for (a, b) in found.iter().zip(&unsure) {
            assert_eq!((a.score, a.wrong), (b.score, b.wrong));
        }
    }

    #[test]
    fn very_few_samples_work() {
        assert_eq!(judge(&[]), []);
        assert_eq!(judge(&[sample("abca", 40)]).len(), 1);
        // No other text, and the tiny model cannot write any word.
        let same = judge(&vec![sample("abca", 40); 9]);
        assert_eq!(same.len(), 9);
        assert!(same.iter().all(|j| j.wrong == f32::INFINITY));
        assert!(same.iter().all(|j| *j == same[0]));
        assert_eq!(judge(&[sample("ab", 40)]).len(), 1);
    }

    #[test]
    fn the_threads_of_the_options_count() {
        let samples: Vec<Sample> = (0..9).map(|i| sample("abca", 40 + i)).collect();
        let expected = judge(&samples);
        for threads in [1, 3] {
            let options = LearnOptions::default().threads(threads);
            let look =
                |m: &Model, lines: &[&Prepared], scale: &Scale, limits, found, stage: Stage| {
                    assert_eq!(found, threads);
                    judge_lines(m, lines, scale, limits, found, stage)
                };
            let found = tiny().judge_with(&samples, &options, &Control::new(), &look);
            assert_eq!(found.unwrap(), expected);
        }
    }

    #[test]
    fn judging_can_be_cancelled() {
        let control = Control::new();
        control.cancel();
        for samples in [&[sample("abca", 40)][..], &[]] {
            let found = tiny().judge(samples, &LearnOptions::default(), &control);
            assert_eq!(found, Err(TrainError::Cancelled));
        }
    }

    /// `text` as Gargot writes it.
    fn written(m: &Model, text: &str, seed: u64) -> Sample {
        let options = Options::default().seed(seed);
        let line = m.write(text, &options, &Control::new()).unwrap();
        Sample {
            text: text.into(),
            strokes: line.strokes,
            checked: false,
        }
    }

    #[test]
    #[ignore = "needs the real model"]
    fn a_wrong_text_among_few_lines_is_not_used() {
        let (m, _) = real_model();
        let texts = [
            "The old miller opens the door",
            "My sister reads a long book",
            "A small dog waits for the bus",
            "Our teacher likes green apples",
            "We paint the fence on Sunday",
        ];
        let mut samples: Vec<Sample> = texts
            .iter()
            .enumerate()
            .map(|(seed, text)| written(&m, text, seed as u64))
            .collect();
        samples[4].text = "Bring two cups of hot coffee".into();
        let found = m
            .judge(&samples, &LearnOptions::default(), &Control::new())
            .unwrap();
        for (s, j) in samples.iter().zip(&found) {
            println!("{:6.3} {:6.3} {:?} {}", j.score, j.wrong, j.verdict, s.text);
        }
        assert!(found[..4].iter().all(|j| j.verdict == Verdict::Use));
        assert_ne!(found[4].verdict, Verdict::Use);
    }

    #[test]
    #[ignore = "needs the real model"]
    fn swapped_texts_are_not_used() {
        let (m, _) = real_model();
        let subjects = ["The old miller", "My sister", "A small dog", "Our teacher"];
        let deeds = [
            "opens the door",
            "reads a long book",
            "waits for the bus",
            "likes green apples",
            "sings every night",
            "paints the fence",
            "counts the stars",
            "bakes fresh bread",
            "writes to a friend",
            "walks by the river",
        ];
        let texts = subjects
            .iter()
            .flat_map(|s| deeds.iter().map(move |d| format!("{s} {d}")));
        let mut samples: Vec<Sample> = texts
            .enumerate()
            .map(|(seed, text)| written(&m, &text, seed as u64))
            .collect();
        assert_eq!(samples.len(), 40);
        // Each of every fourth line gets the text of the next of them.
        let swapped: Vec<usize> = (0..40).step_by(4).collect();
        let first = samples[0].text.clone();
        for pair in swapped.windows(2) {
            samples[pair[0]].text = samples[pair[1]].text.clone();
        }
        samples[swapped[9]].text = first;

        let started = std::time::Instant::now();
        let found = m
            .judge(&samples, &LearnOptions::default(), &Control::new())
            .unwrap();
        println!("judged in {:?}", started.elapsed());
        let (mut wrong_used, mut right_used) = (0, 0);
        for (i, (s, j)) in samples.iter().zip(&found).enumerate() {
            let is_swapped = swapped.contains(&i);
            println!(
                "{i:2} {} {:6.3} {:6.3} {:?} {}",
                if is_swapped { "swapped" } else { "       " },
                j.score,
                j.wrong,
                j.verdict,
                s.text
            );
            if j.verdict == Verdict::Use {
                if is_swapped {
                    wrong_used += 1;
                } else {
                    right_used += 1;
                }
            }
        }
        println!("used: {right_used} of 30 right, {wrong_used} of 10 swapped");
        assert_eq!(wrong_used, 0);
        assert!(right_used >= 25, "{right_used}");
    }
}
