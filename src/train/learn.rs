//! Learning a handwriting: from text and pen strokes to a model that writes
//! in that hand. Nobody decides anything in between, numbers do.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use super::course::{Kept, Network, READER, WRITER, train};
use super::judge::{Limits, Look, judge_lines};
use super::sample::{Line, Prepared, Scale, prepare_all};
use super::weights::Weights;
use super::writer::Reward;
use super::{Sample, Skip, TrainError, Verdict, reader};
use crate::control::{Control, Stage};
use crate::measure::{MOST_WORDS, MeasureError, Readable};
use crate::model::Model;
use crate::net::Rng;
use crate::reader::PASS;
use crate::rounds::in_parallel;

/// The fewest good lines that are enough to learn from.
const FEWEST_LINES: usize = 50;
/// One line of this many is held back.
const HELD_BACK: usize = 10;
/// How much it counts for the network that writes whether its writing can be
/// read. With 0 it learns only to move the pen as the person does. The time
/// estimates, see `JUDGE_TIME`, assume that it is not 0.
const READING_WEIGHT: f32 = 1.0;

/// How learning goes on. [`LearnOptions::default`] is a good start.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LearnOptions {
    seed: u64,
    threads: Option<usize>,
}

impl LearnOptions {
    /// Another seed holds back other lines and mixes them in another way. The
    /// same seed and the same number of threads give the same model, but only
    /// on the same computer and with the same version of this crate.
    #[must_use]
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// About how many threads work at the same time, at least 1. Without it
    /// one per core.
    #[must_use]
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads.max(1));
        self
    }

    pub(super) fn thread_count(&self) -> usize {
        let cores = || std::thread::available_parallelism().map_or(1, usize::from);
        self.threads.unwrap_or_else(cores)
    }
}

/// A model that writes in the hand of the samples.
#[derive(Debug)]
#[non_exhaustive]
pub struct Learned {
    /// The new model.
    pub model: Model,
    /// How the learning went.
    pub report: Report,
}

/// How the learning went.
///
/// The lists have the places of samples in the slice that was given to
/// [`Model::learn`], from 0 on and in order. Samples with the same text and the
/// same strokes are copies and one line: `used` counts it once, but the lists
/// have the place of every copy. So `used` and the lengths of the lists add up
/// to the number of samples only when there are no copies.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Report {
    /// How many lines the model learned from or was tested with.
    pub used: usize,
    /// The samples that were left out because their text may be wrong. A
    /// person can look at them, see [`Sample::checked`].
    pub ask: Vec<usize>,
    /// The samples that were left out because their text is wrong.
    pub dropped: Vec<usize>,
    /// The samples that nothing can learn from, and why.
    pub skipped: Vec<(usize, Skip)>,
    /// How many rounds the network that writes learned. The new model has an
    /// average of its weights over several rounds, as the weights of one round
    /// alone can write much worse than those of the next. `after` is about
    /// this average, too.
    pub rounds: usize,
    /// How badly the model wrote this hand at the start: the loss for each
    /// point of the lines that were held back. Lower is better, and it can
    /// be below zero. It is only about the pen: the network also learns to
    /// write so that it can be read, but that is not in this number.
    pub before: f64,
    /// The same for the new model. It can be higher than `before` when the
    /// model got better at writing readable instead.
    pub after: f64,
    /// How many of its test words can be read. These are other tries than those
    /// that chose the round, so it can be a little less than half. It can be
    /// much less when no round had half of the words.
    pub readable: Readable,
}

impl Model {
    /// Learns to write as in the `samples`, starting from this model, which
    /// stays as it is. The new one is called `name`. All samples must have
    /// the same unit.
    ///
    /// The longer it learns, the closer the writing comes to the hand and the
    /// less of it can be read. So after every round the new model writes 160
    /// test words. It keeps the best of the rounds in which at least half of
    /// the words can be read. The best is the closest to the hand, where it
    /// also counts a little how well the writing can be read. The learning
    /// ends after two rounds in a row with less than half, or when it does not
    /// get better. When no round has half of the words, the best of all is
    /// kept. Either one has to be better than this model.
    ///
    /// It takes minutes on a fast computer, and can take hours on an old one or
    /// with one thread. It uses many cores, and about 1 to 1.5 GB of memory for
    /// 1000 lines. `control` tells another thread how far it is, and stops it.
    pub fn learn(
        &self,
        name: &str,
        samples: &[Sample],
        options: &LearnOptions,
        control: &Control,
    ) -> Result<Learned, TrainError> {
        learn_with(self, name, samples, options, control, &judge_lines, measure)
    }
}

/// The steps of learning, in their order. `look` judges the lines in the
/// first and the third one, `measure` is the last one.
fn learn_with(
    base: &Model,
    name: &str,
    samples: &[Sample],
    options: &LearnOptions,
    control: &Control,
    look: &Look,
    measure: impl FnOnce(Model, &Run) -> Result<(Model, Readable), TrainError>,
) -> Result<Learned, TrainError> {
    let (mut prepared, mut skipped) = (Vec::new(), Vec::new());
    for (i, line) in prepare_all(base, samples).into_iter().enumerate() {
        match line {
            Ok(line) => prepared.push(line),
            Err(skip) => skipped.push((i, skip)),
        }
    }
    let prepared = without_copies(prepared);
    let mut run = Run::new(options, control, prepared.len());

    let (good, unsure) = judge(base, &prepared, look, &mut run)?;
    let scale = Scale::of(&good);
    let mut lines = Lines::default();
    lines.add(on_scale(&scale, &good), run.seed_for(HOLD_BACK));
    let m = learn_to_read(base, name, &scale, &lines, &run)?;
    let left_out = judge_again(&m, &unsure, &scale, look, &mut lines, &mut run)?;
    let m = set_limit(m, &lines.held, &run)?;
    let (m, writer) = learn_to_write(&m, &lines, READING_WEIGHT, &run)?;
    let (model, readable) = measure(m, &run)?;
    control.finish();

    let places = |verdict| {
        let of_it = left_out.iter().filter(|(_, found)| *found == verdict);
        let mut places: Vec<usize> = of_it.flat_map(|(line, _)| line.places.clone()).collect();
        places.sort();
        places
    };
    let report = Report {
        used: lines.learn.len() + lines.held.len(),
        ask: places(Verdict::Ask),
        dropped: places(Verdict::Drop),
        skipped,
        rounds: writer.rounds,
        before: writer.before.plain,
        after: writer.after.plain,
        readable,
    };
    Ok(Learned { model, report })
}

/// Every line once. Lines with the same text and the same strokes are copies,
/// wherever they are on the page. When a person checked one, all count as
/// checked.
fn without_copies(lines: Vec<Prepared>) -> Vec<Prepared> {
    let mut each: Vec<Prepared> = Vec::new();
    let mut places: HashMap<_, usize> = HashMap::new();
    for line in lines {
        let strokes: Vec<_> = line.points.iter().map(|p| p.map(f32::to_bits)).collect();
        match places.entry((line.text.clone(), strokes)) {
            Entry::Occupied(place) => {
                let first = &mut each[*place.get()];
                first.checked |= line.checked;
                first.places.extend(line.places);
            }
            Entry::Vacant(place) => {
                place.insert(each.len());
                each.push(line);
            }
        }
    }
    each
}

/// Step 1: the lines whose text is right, and all others.
fn judge<'a>(
    base: &Model,
    lines: &'a [Prepared],
    look: &Look,
    run: &mut Run,
) -> Result<(Vec<&'a Prepared>, Vec<&'a Prepared>), TrainError> {
    let lines: Vec<&Prepared> = lines.iter().collect();
    // The unit of the strokes is unknown, so not the scale of the model.
    let scale = Scale::of(&lines);
    let stage = run.stage(Step::Judge, lines.len());
    let judged = look(base, &lines, &scale, Limits::FIRST, run.threads, stage)?;
    let (mut good, mut unsure) = (Vec::new(), Vec::new());
    for (line, judged) in lines.into_iter().zip(judged) {
        if judged.verdict == Verdict::Use {
            good.push(line);
        } else {
            unsure.push(line);
        }
    }
    if good.len() < FEWEST_LINES {
        return Err(TrainError::TooLittle {
            found: good.len(),
            needed: FEWEST_LINES,
        });
    }
    run.used = good.len();
    Ok((good, unsure))
}

/// Step 2: the model for this hand, whose reader has learned to read it.
fn learn_to_read(
    base: &Model,
    name: &str,
    scale: &Scale,
    lines: &Lines,
    run: &Run,
) -> Result<Model, TrainError> {
    // In the unit of the old model: that of the strokes can be so large or
    // small that no model file takes it.
    let unit = f64::from(base.header().std[1]) / f64::from(scale.std[1]);
    let [mean, std] = [scale.mean, scale.std].map(|v| v.map(|v| (f64::from(v) * unit) as f32));
    let learned = train(Network::Reader, base, lines, run)?;
    let m = learned.weights.put_into(base);
    m.and_then(|m| m.with_hand(name, mean, std))
        .map_err(|_| TrainError::Damaged)
}

/// Step 3: looks again at the `unsure` lines, with the reader that knows the
/// hand now. The good ones join the `lines`. Gives the others and their
/// verdicts.
fn judge_again<'a>(
    m: &Model,
    unsure: &[&'a Prepared],
    scale: &Scale,
    look: &Look,
    lines: &mut Lines,
    run: &mut Run,
) -> Result<Vec<(&'a Prepared, Verdict)>, TrainError> {
    let stage = run.stage(Step::JudgeAgain, unsure.len());
    let judged = look(m, unsure, scale, Limits::AGAIN, run.threads, stage)?;
    let (mut good, mut left_out) = (Vec::new(), Vec::new());
    for (line, judged) in unsure.iter().zip(judged) {
        if judged.verdict == Verdict::Use {
            good.push(*line);
        } else {
            left_out.push((*line, judged.verdict));
        }
    }
    run.used += good.len();
    lines.add(on_scale(scale, &good), run.seed_for(HOLD_BACK_AGAIN));
    Ok(left_out)
}

/// Step 4: a try can be read when it reads as well as this person's own lines.
/// Only the reader says so, so it is known before the writer learns.
fn set_limit(m: Model, held: &[Line], run: &Run) -> Result<Limited, TrainError> {
    let w = Weights::of(&m, Network::Reader.name());
    let stage = run.stage(Step::Limit, held.len());
    let score = |i: usize| {
        let found = reader::loss(&w, &[&held[i]], 1, &run.control.stop)?;
        stage.add(1);
        Some(found.mean as f32)
    };
    let scores = in_parallel(0..held.len(), run.threads, &score);
    let scores: Option<Vec<f32>> = scores.into_iter().collect();
    let limit = limit(scores.ok_or(TrainError::Cancelled)?);
    stage.finish();
    Ok(Limited(m.with_pass(limit)))
}

/// A model with the limit of this person. Only `set_limit` makes one, so the
/// writer cannot learn before the limit is known.
struct Limited(Model);

/// Step 5: the model whose writer has learned the hand, and how that went. The
/// reader of `m` says how well its writing can be read, which counts as much as
/// `reading` says, and the limit of `m` which words can be read.
fn learn_to_write(
    Limited(m): &Limited,
    lines: &Lines,
    reading: f32,
    run: &Run,
) -> Result<(Model, Kept<Weights>), TrainError> {
    let reward = Reward::new(m, reading);
    let learned = train(Network::Writer(reward.as_ref()), m, lines, run)?.check_gain()?;
    let m = learned.weights.put_into(m);
    Ok((m.map_err(|_| TrainError::Damaged)?, learned))
}

/// Step 6: the heights of the letters, and how many words can be read.
fn measure(m: Model, run: &Run) -> Result<(Model, Readable), TrainError> {
    let stage = run.stage(Step::Measure, MOST_WORDS);
    m.measure(run.threads, stage).map_err(|e| match e {
        MeasureError::Cancelled => TrainError::Cancelled,
        MeasureError::Unreadable => TrainError::Unreadable,
    })
}

/// The score that 3 of 4 lines reach, within what a limit can be.
fn limit(mut scores: Vec<f32>) -> f32 {
    scores.sort_by(f32::total_cmp);
    let last = (scores.len() * 3).div_ceil(4).saturating_sub(1);
    let reached = scores.get(last).copied().unwrap_or(PASS);
    reached.clamp(PASS, 1.0)
}

/// What the random numbers are for, so that each use has its own.
const HOLD_BACK: u64 = 0;
const HOLD_BACK_AGAIN: u64 = 1;

/// What all steps need to know.
pub(crate) struct Run<'a> {
    seed: u64,
    pub(crate) threads: usize,
    pub(crate) control: &'a Control,
    /// How many lines there are, and how many of them are learned from.
    all: usize,
    used: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Step {
    Judge,
    Reader,
    JudgeAgain,
    Limit,
    Writer,
    Measure,
}

impl Step {
    const ALL: [Step; 6] = [
        Step::Judge,
        Step::Reader,
        Step::JudgeAgain,
        Step::Limit,
        Step::Writer,
        Step::Measure,
    ];
}

impl<'a> Run<'a> {
    /// The whole progress: fine enough for many steps, and it fits in 32 bits.
    const WHOLE: usize = 1_000_000_000;

    pub(super) fn new(options: &LearnOptions, control: &'a Control, all: usize) -> Run<'a> {
        control.start(Run::WHOLE);
        Run {
            seed: options.seed,
            threads: options.thread_count(),
            control,
            all,
            // The best guess until they are judged.
            used: all,
        }
    }

    pub(crate) fn seed_for(&self, what: u64) -> u64 {
        Rng::derive(self.seed, what)
    }

    /// About how long a step takes. 1 is the time in which the writer learns
    /// from a line once.
    fn time(&self, step: Step) -> f64 {
        let (all, used) = (self.all as f64, self.used as f64);
        match step {
            Step::Judge => JUDGE_TIME * all,
            Step::Reader => READER_TIME * READER.rounds as f64 * used,
            Step::JudgeAgain => JUDGE_TIME * (all - used),
            Step::Limit => LIMIT_TIME * used / HELD_BACK as f64,
            Step::Writer => WRITER.rounds as f64 * (used + WORD_TIME * MOST_WORDS as f64),
            Step::Measure => WORD_TIME * MOST_WORDS as f64,
        }
    }

    /// The part of the progress for a step that counts to `count`.
    pub(crate) fn stage(&self, step: Step, count: usize) -> Stage<'a> {
        let open = Step::ALL[step as usize..].iter().map(|s| self.time(*s));
        let share = self.time(step) / open.sum::<f64>();
        self.control.stage(count, share)
    }
}

/// How long it takes to judge a line, to learn to read it once, to find its
/// score for the limit and to write a word. Measured with the Ductus model
/// and 120 lines: the writer learned from a line in about 150 ms, with the
/// reward for readable writing. A word took 0.6 of that in the rounds of the
/// writer and 0.25 in an earlier check at the end, both on a busy computer;
/// 0.5 lies between them. The average of the weights takes no time worth counting,
/// but gets better so evenly that nearly all rounds were needed in the test
/// `it_learns_another_hand`.
const JUDGE_TIME: f64 = 0.4;
const READER_TIME: f64 = 0.4;
const LIMIT_TIME: f64 = 0.2;
const WORD_TIME: f64 = 1.0 / WORDS_OF_A_LINE as f64;

/// So many words are written in the time in which the writer learns from a
/// line once.
pub(super) const WORDS_OF_A_LINE: usize = 2;

/// The lines to learn from, and those that are only looked at to see whether
/// the learning helps. They are the same for both networks.
#[derive(Default)]
pub(crate) struct Lines {
    pub(crate) learn: Vec<Line>,
    pub(crate) held: Vec<Line>,
}

impl Lines {
    /// Adds lines and holds back some of them. The others stay where they are.
    /// The same text is never on both sides: who has learned a text does
    /// better with it, so it would tell nothing.
    fn add(&mut self, lines: Vec<Line>, seed: u64) {
        let has = |side: &[Line], line: &Line| side.iter().any(|l| l.text == line.text);
        let mut new = Vec::new();
        for line in lines {
            if has(&self.held, &line) {
                self.held.push(line);
            } else if has(&self.learn, &line) {
                self.learn.push(line);
            } else {
                new.push(line);
            }
        }
        let all = self.learn.len() + self.held.len() + new.len();
        let wanted = (all / HELD_BACK).saturating_sub(self.held.len());
        let texts: Vec<&[usize]> = new.iter().map(|line| &line.text[..]).collect();
        let (learn, held) = hold_back(&texts, wanted, self.held.is_empty(), seed);
        let pick = |of: Vec<usize>| of.into_iter().map(|i| new[i].clone());
        self.learn.extend(pick(learn));
        self.held.extend(pick(held));
    }
}

fn on_scale(scale: &Scale, lines: &[&Prepared]) -> Vec<Line> {
    lines.iter().map(|line| Line::new(scale, line)).collect()
}

/// The numbers of the lines with these `texts`, split into those to learn from
/// and those that are held back: about `wanted`, and one text in any case when
/// there `must` be one. All lines with the same text stay together.
fn hold_back(texts: &[&[usize]], wanted: usize, must: bool, seed: u64) -> (Vec<usize>, Vec<usize>) {
    // In the order of their first line, so that the seed decides alone.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut group_of = HashMap::new();
    for (i, text) in texts.iter().enumerate() {
        let group = *group_of.entry(text).or_insert(groups.len());
        if group == groups.len() {
            groups.push(Vec::new());
        }
        groups[group].push(i);
    }
    let order = mixed(groups.len(), seed);
    let mut is_held = vec![false; groups.len()];
    let mut held = 0;
    for group in &order {
        let with = held + groups[*group].len();
        if with.abs_diff(wanted) < held.abs_diff(wanted) {
            is_held[*group] = true;
            held = with;
        }
    }
    if held == 0 && must {
        let smallest = order.iter().min_by_key(|group| groups[**group].len());
        smallest
            .into_iter()
            .for_each(|group| is_held[*group] = true);
    }
    let side = |held: bool| {
        let own = order.iter().filter(|group| is_held[**group] == held);
        own.flat_map(|group| groups[*group].clone()).collect()
    };
    (side(false), side(true))
}

/// The numbers up to `count` in an order the `seed` gives.
pub(crate) fn mixed(count: usize, seed: u64) -> Vec<usize> {
    let mut rng = Rng::new(seed);
    let mut all: Vec<usize> = (0..count).collect();
    for i in (1..count).rev() {
        all.swap(i, (rng.uniform() * (i + 1) as f64) as usize);
    }
    all
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::line::Options;
    use crate::measure::WORDS;
    use crate::testing::{real_model, tiny};
    use crate::train::judge::Judgement;
    use crate::train::sample::prepare;
    use crate::train::testing::{late_points, wavy_line};
    use crate::train::writer;

    /// Lines the tiny model can learn from. Its reader reads nothing, so a
    /// person has checked them.
    fn good(count: usize) -> Vec<Sample> {
        // Another text for each line.
        let text = |seed: usize| {
            let letter = |place| ['a', 'b', 'c'][seed / 3_usize.pow(place) % 3];
            (0..8).map(letter).collect()
        };
        let sample = |seed: usize| {
            let mut at = [0.0, 0.0];
            let line = wavy_line(4, 60, seed as u64);
            let stroke = line.steps.iter().map(|step| {
                at = [at[0] + f64::from(step[0]), at[1] + f64::from(step[1])];
                at
            });
            Sample {
                text: text(seed),
                strokes: vec![stroke.collect()],
                checked: true,
            }
        };
        (0..count).map(sample).collect()
    }

    /// Learns with the tiny model, without the words at the end: it cannot
    /// write them.
    fn learn(samples: &[Sample], options: &LearnOptions) -> Learned {
        let measure = |m, _: &Run| Ok((m, NONE));
        let control = Control::new();
        let base = tiny();
        let look = &judge_lines;
        let learned = learn_with(&base, "mine", samples, options, &control, look, measure);
        assert_eq!(control.progress(), 1.0);
        learned.unwrap()
    }

    fn all_used(report: &Report) -> bool {
        report.ask.is_empty() && report.dropped.is_empty() && report.skipped.is_empty()
    }

    const NONE: Readable = Readable {
        passed: 0,
        tries: 0,
    };

    #[test]
    fn too_little_ink_is_said() {
        let mut samples = good(49);
        // These two are not good lines.
        let mut unchecked = good(2);
        unchecked.iter_mut().for_each(|s| s.checked = false);
        unchecked[1].text = "ab".into();
        samples.extend(unchecked);
        let control = Control::new();
        let found = tiny().learn("mine", &samples, &LearnOptions::default(), &control);
        let expected = TrainError::TooLittle {
            found: 49,
            needed: 50,
        };
        assert_eq!(found.err(), Some(expected));
        // Only the first step was done.
        assert!(control.progress() < 0.5, "{}", control.progress());
    }

    #[test]
    fn held_back_lines_are_never_learned_from() {
        let texts: Vec<[usize; 1]> = (0..50).map(|i| [i]).collect();
        let texts: Vec<&[usize]> = texts.iter().map(|t| &t[..]).collect();
        let hold_back = |seed| hold_back(&texts, 5, true, seed);
        let (learn, held) = hold_back(3);
        assert_eq!((learn.len(), held.len()), (45, 5));
        let mut all = [&learn[..], &held].concat();
        all.sort();
        assert_eq!(all, (0..50).collect::<Vec<_>>());
        assert_eq!(hold_back(3), (learn, held.clone()));
        assert_ne!(hold_back(4).1, held);
    }

    #[test]
    fn lines_that_join_do_not_change_the_others() {
        let texts = |lines: &[Line]| lines.iter().map(|l| l.text[0]).collect::<Vec<_>>();
        let mut lines = Lines::default();
        lines.add(with_texts(0..60), 1);
        let (learn, held) = (texts(&lines.learn), texts(&lines.held));
        lines.add(with_texts(60..90), 2);
        assert_eq!((lines.learn.len(), lines.held.len()), (81, 9));
        assert_eq!(texts(&lines.learn)[..54], learn);
        assert_eq!(texts(&lines.held)[..6], held);
        let mut all = [texts(&lines.learn), texts(&lines.held)].concat();
        all.sort();
        assert_eq!(all, (0..90).collect::<Vec<_>>());
    }

    /// The first 60 lines are good at once, the others when the model of this
    /// hand reads them with the strict limits.
    #[test]
    fn the_second_look_is_with_the_learned_reader() {
        let base = tiny();
        let seen = std::sync::Mutex::new(Vec::new());
        let reader = |m: &Model| m.numbers("reader.fc.weight");
        let look = |m: &Model, lines: &[&Prepared], _: &Scale, limits, _, stage: Stage| {
            let mut seen = seen.lock().unwrap();
            let second = !seen.is_empty();
            seen.push((m.name().to_owned(), reader(m), limits, lines.len()));
            stage.finish();
            let judged = |i| Judgement {
                score: 0.5,
                wrong: 5.0,
                verdict: if second || i < 60 {
                    Verdict::Use
                } else {
                    Verdict::Ask
                },
            };
            Ok((0..lines.len()).map(judged).collect())
        };
        let measure = |m, _: &Run| Ok((m, NONE));
        let (samples, control) = (good(80), Control::new());
        let options = LearnOptions::default().threads(2);
        let learned = learn_with(&base, "mine", &samples, &options, &control, &look, measure);
        let Learned { model, report } = learned.unwrap();
        assert_eq!(report.used, 80);
        assert!(all_used(&report));
        assert_ne!(reader(&model), reader(&base));
        let expected = [
            ("tiny".to_owned(), reader(&base), Limits::FIRST, 80),
            ("mine".to_owned(), reader(&model), Limits::AGAIN, 20),
        ];
        assert!(*seen.lock().unwrap() == expected);
    }

    /// The texts of both sides, sorted and each once.
    fn sides(lines: &Lines) -> [Vec<usize>; 2] {
        [&lines.learn, &lines.held].map(|side| {
            let mut texts: Vec<usize> = side.iter().map(|l| l.text[0]).collect();
            texts.sort();
            texts.dedup();
            texts
        })
    }

    /// Lines with these texts, each a number.
    fn with_texts(texts: impl IntoIterator<Item = usize>) -> Vec<Line> {
        let line = |i| Line {
            text: vec![i],
            steps: Vec::new(),
        };
        texts.into_iter().map(line).collect()
    }

    #[test]
    fn the_same_text_is_never_on_both_sides() {
        for seed in 0..20 {
            // 20 texts, each written 5 times.
            let mut lines = Lines::default();
            lines.add(with_texts((0..100).map(|i| i % 20)), seed);
            assert_eq!((lines.learn.len(), lines.held.len()), (90, 10));
            let [learn, held] = sides(&lines);
            assert!(held.iter().all(|t| !learn.contains(t)), "{held:?}");
            // Late ones go to the side of their text, new ones to any.
            lines.add(with_texts(0..60), seed + 100);
            assert_eq!((lines.learn.len(), lines.held.len()), (144, 16));
            let [learn_now, held_now] = sides(&lines);
            assert!(held_now.iter().all(|t| !learn_now.contains(t)));
            assert!(learn.iter().all(|t| learn_now.contains(t)));
            assert!(held.iter().all(|t| held_now.contains(t)));
        }
    }

    #[test]
    fn something_is_always_held_back() {
        for (texts, held) in [
            // No text is near 6 of 60 lines: the rarest is taken.
            ([20, 15, 25], 15),
            ([1, 30, 29], 1),
        ] {
            let mut lines = Lines::default();
            let each = texts.iter().enumerate();
            lines.add(with_texts(each.flat_map(|(i, n)| vec![i; *n])), 3);
            assert_eq!(lines.held.len(), held, "{texts:?}");
            assert_eq!(sides(&lines)[1].len(), 1);
        }
    }

    #[test]
    fn one_text_alone_is_no_gain() {
        let mut samples = good(50);
        samples.iter_mut().for_each(|s| s.text = "abca".into());
        let options = LearnOptions::default().threads(2);
        let found = tiny().learn("mine", &samples, &options, &Control::new());
        assert_eq!(found.err(), Some(TrainError::NoGain));
    }

    /// Not even a person who checked it makes it a line to learn from.
    #[test]
    fn a_line_that_jumps_changes_nothing_in_what_is_learned() {
        let options = LearnOptions::default().threads(2);
        let samples = good(60);
        let alone = learn(&samples, &options);
        for (point, far) in [(30, 1e5), (59, 3e4)] {
            let mut samples = samples.clone();
            let mut bad = good(61).remove(60);
            assert!(bad.checked);
            bad.strokes[0][point][0] = far;
            samples.insert(20, bad);
            let found = learn(&samples, &options);
            let expected = Report {
                skipped: vec![(20, Skip::Jumps)],
                ..alone.report.clone()
            };
            assert_eq!(found.report, expected);
            assert!(found.model.to_bytes() == alone.model.to_bytes());
        }
    }

    #[test]
    fn a_copy_of_a_sample_counts_once() {
        let mut samples = good(49);
        let mut copy = samples[3].clone();
        // The same text and strokes, somewhere else on the page.
        copy.text = format!(" {} ", copy.text);
        for p in copy.strokes.iter_mut().flatten() {
            p[0] += 1024.0;
        }
        samples.push(copy);
        samples.push(samples[7].clone());
        let go = |samples: &[Sample]| {
            tiny().learn("mine", samples, &LearnOptions::default(), &Control::new())
        };
        let expected = TrainError::TooLittle {
            found: 49,
            needed: 50,
        };
        assert_eq!(go(&samples).err(), Some(expected));
        // The same text written again is another line.
        samples[49].strokes = good(60)[55].strokes.clone();
        let used = learn(&samples, &LearnOptions::default().threads(2))
            .report
            .used;
        assert_eq!(used, 50);
    }

    #[test]
    fn a_copy_is_checked_when_one_of_them_is() {
        let mut samples = good(50);
        samples.insert(0, samples[8].clone());
        samples[0].checked = false;
        let report = learn(&samples, &LearnOptions::default().threads(2)).report;
        assert_eq!(report.used, 50);
        assert!(all_used(&report));
    }

    #[test]
    fn strokes_no_model_can_hold_are_said() {
        let mut samples = good(50);
        for p in samples
            .iter_mut()
            .flat_map(|s| s.strokes.iter_mut().flatten())
        {
            p[0] *= 1e9;
        }
        let options = LearnOptions::default().threads(2);
        let found = tiny().learn("mine", &samples, &options, &Control::new());
        assert_eq!(found.err(), Some(TrainError::Damaged));
    }

    /// How soon it ends is counted and not timed, so a busy computer changes
    /// nothing. That a single line can be stopped is tested with the networks.
    #[test]
    fn it_can_be_cancelled_at_any_time() {
        let samples = {
            let mut samples = good(70);
            // Some to judge a second time.
            samples[60..].iter_mut().for_each(|s| s.checked = false);
            samples
        };
        let options = LearnOptions::default().threads(2);
        for part in [0.01, 0.05, 0.1, 0.15, 0.2, 0.4, 0.7, 0.93, 0.97, 0.99] {
            let control = Control::new();
            let at = (part * Run::WHOLE as f64) as usize;
            control.cancel_at.store(at, Ordering::Relaxed);
            late_points(&control.stop);
            let (found, seen) = watched(&control, || {
                tiny().learn("mine", &samples, &options, &control)
            });
            assert_eq!(found.err(), Some(TrainError::Cancelled), "{part}");
            assert!(seen.is_sorted(), "{seen:?}");
            assert!(
                (part..1.0).contains(seen.last().unwrap()),
                "{part}: {seen:?}"
            );
            let steps = control.late.load(Ordering::Relaxed);
            let points = late_points(&control.stop);
            // Each of the two threads can be at the end of a line just then.
            assert!(steps <= 2, "{part}: {steps} steps after the cancel");
            // Less than the points of a single line.
            assert!(points < 60, "{part}: {points} points after the cancel");
        }
    }

    #[test]
    fn good_lines_of_the_second_look_join() {
        let m = tiny();
        let mut samples = good(21);
        samples[4].strokes[0].truncate(3);
        let prepared: Vec<Prepared> = samples.iter().map(|s| prepare(&m, s).unwrap()).collect();
        let unsure: Vec<&Prepared> = prepared.iter().collect();
        let scale = Scale::of(&unsure);
        let control = Control::new();
        let mut run = Run::new(&LearnOptions::default(), &control, 81);
        run.used = 60;
        let mut lines = Lines::default();
        let left_out =
            judge_again(&m, &unsure, &scale, &judge_lines, &mut lines, &mut run).unwrap();
        assert_eq!(left_out, [(unsure[4], Verdict::Drop)]);
        assert_eq!((lines.learn.len(), lines.held.len()), (18, 2));
        assert_eq!(run.used, 80);
    }

    #[test]
    fn the_limit_is_what_three_of_four_lines_reach() {
        assert_eq!(limit(vec![0.9, 0.2, 0.3, 0.4]), 0.4);
        assert_eq!(limit(vec![0.5, 0.3, 0.2, 0.6, 0.4]), 0.5);
        assert_eq!(limit(vec![0.1; 5]), 0.15);
        assert_eq!(limit(vec![3.0; 5]), 1.0);
        assert_eq!(limit(vec![0.2, f32::INFINITY]), 1.0);
    }

    #[test]
    fn the_new_model_has_learned() {
        let m = tiny();
        let samples = good(60);
        let Learned { model, report } = learn(&samples, &LearnOptions::default().threads(2));
        assert_eq!(report.used, 60);
        assert!(all_used(&report));
        assert!((1..=30).contains(&report.rounds));
        assert!(report.after < report.before, "{report:?}");
        assert_eq!(model.name(), "mine");
        for name in ["writer.output_layer.weight", "reader.fc.weight"] {
            assert_ne!(model.numbers(name), m.numbers(name), "{name}");
        }
        // It writes in the scale of the samples, in the unit of the old model.
        let lines: Vec<Prepared> = samples.iter().map(|s| prepare(&m, s).unwrap()).collect();
        let scale = Scale::of(&lines.iter().collect::<Vec<_>>());
        let header = model.header();
        assert_eq!(header.std[1], m.header().std[1]);
        let unit = header.std[1] / scale.std[1];
        assert!((header.std[0] / scale.std[0] / unit - 1.0).abs() < 1e-5);
        assert!((header.mean[0] / scale.mean[0] / unit - 1.0).abs() < 1e-5);
        assert!((0.15..=1.0).contains(&model.pass()));
        assert!(Model::from_bytes(&model.to_bytes()).is_ok());
    }

    /// Two models that differ only in their readers learn to write the same
    /// without the reward, and not with it.
    #[test]
    fn with_a_weight_of_zero_nothing_is_read() {
        let m = tiny();
        let mut other = Weights::of(&m, "reader");
        other.get_mut("reader.fc.bias").data[1] += 2.0;
        let other = other.put_into(&m).unwrap();
        let prepared: Vec<Prepared> = good(50).iter().map(|s| prepare(&m, s).unwrap()).collect();
        let prepared: Vec<&Prepared> = prepared.iter().collect();
        let mut lines = Lines::default();
        lines.add(on_scale(&Scale::of(&prepared), &prepared), 1);
        let control = Control::new();
        let run = Run::new(&LearnOptions::default().threads(2), &control, 50);
        let go = |m: &Limited, reading| {
            let (m, kept) = learn_to_write(m, &lines, reading, &run).unwrap();
            let reward = Reward::new(&m, reading);
            let held: Vec<&Line> = lines.held.iter().collect();
            let w = Weights::of(&m, "writer");
            let found = writer::loss(&w, &held, reward.as_ref(), 2, &control.stop).unwrap();
            let read = found.reading.map_or(0.0, |found| found.mean);
            assert_eq!(read > 0.0, reading > 0.0);
            let whole = kept.after.plain + f64::from(reading) * read;
            assert!((kept.after.whole - whole).abs() < 1e-9, "{kept:?}");
            w.0.into_values().flat_map(|t| t.data).collect::<Vec<_>>()
        };
        assert!(Reward::new(&m, 0.0).is_none());
        let (m, other) = (Limited(m), Limited(other));
        assert!(go(&m, 0.0) == go(&other, 0.0));
        assert!(go(&m, 3.0) != go(&other, 3.0));
    }

    #[test]
    fn the_same_seed_gives_the_same_model() {
        let samples = good(50);
        let go = |seed| {
            let options = LearnOptions::default().threads(3).seed(seed);
            let Learned { model, report } = learn(&samples, &options);
            (model.to_bytes(), report)
        };
        let first = go(1);
        assert!(go(1) == first);
        assert!(go(2) != first);
    }

    #[test]
    fn samples_that_are_not_good_are_in_the_report() {
        let mut samples = good(56);
        samples[5].checked = false;
        samples[9].text = "ab".into();
        // Too few points for the letters.
        samples[7].strokes[0].truncate(3);
        // Copies: one that is used, and two of those that are not.
        samples.extend([1, 7, 5].map(|i| samples[i].clone()));
        samples.push(Sample::new("abcü", Vec::new()));
        let report = learn(&samples, &LearnOptions::default().threads(2)).report;
        assert_eq!(report.used, 53);
        // Which of the two the tiny model says about 5 does not matter.
        let mut left_out = [&report.ask[..], &report.dropped].concat();
        left_out.sort();
        assert_eq!(left_out, [5, 7, 57, 58]);
        assert!(report.ask.is_sorted() && report.dropped.is_sorted());
        assert!([7, 57].iter().all(|i| report.dropped.contains(i)));
        let skipped = [(9, Skip::TooShort), (59, Skip::UnknownLetters("ü".into()))];
        assert_eq!(report.skipped, skipped);
        // Nothing in it is private.
        assert!(!format!("{report:?}").contains('ü'));
    }

    #[test]
    fn a_very_large_or_small_unit_gives_a_model_that_can_be_saved() {
        for unit in [1e-9, 1e9] {
            let mut samples = good(50);
            for v in samples
                .iter_mut()
                .flat_map(|s| s.strokes.iter_mut().flatten().flatten())
            {
                *v *= unit;
            }
            let model = learn(&samples, &LearnOptions::default().threads(2)).model;
            assert!(Model::from_bytes(&model.to_bytes()).is_ok(), "{unit}");
        }
    }

    /// Every progress another thread sees while `work` runs.
    fn watched<T: Send>(control: &Control, work: impl FnOnce() -> T + Send) -> (T, Vec<f64>) {
        std::thread::scope(|s| {
            let working = s.spawn(work);
            let mut seen = Vec::new();
            while !working.is_finished() {
                seen.push(control.progress());
                std::thread::sleep(Duration::from_micros(200));
            }
            seen.push(control.progress());
            (working.join().unwrap(), seen)
        })
    }

    #[test]
    fn progress_never_goes_back() {
        let control = Control::new();
        let mut samples = good(80);
        // Some to judge a second time.
        samples[60..].iter_mut().for_each(|s| s.checked = false);
        let options = LearnOptions::default().threads(2);
        let (found, seen) = watched(&control, || {
            tiny().learn("mine", &samples, &options, &control)
        });
        // It has gone through all steps: only the words cannot be read.
        assert_eq!(found.err(), Some(TrainError::Unreadable));
        assert!(seen.is_sorted(), "{seen:?}");
        assert_eq!(seen.last(), Some(&1.0));
        let between = seen.iter().filter(|p| (0.05..0.95).contains(*p));
        assert!(between.count() > 5, "{seen:?}");
    }

    #[test]
    fn the_steps_share_the_progress_by_their_time() {
        let control = Control::new();
        let mut run = Run::new(&LearnOptions::default(), &control, 100);
        run.used = 60;
        for step in Step::ALL {
            let before = control.progress();
            run.stage(step, 7).finish();
            assert!(control.progress() > before, "{step:?}");
        }
        assert_eq!(control.progress(), 1.0);
    }

    /// Lines of made-up sentences, written by `m` and then slanted and made
    /// wider: another hand.
    fn another_hand(m: &Model) -> Vec<Sample> {
        let subjects = [
            "The old miller",
            "My sister",
            "A small dog",
            "Our teacher",
            "The quiet judge",
            "Every farmer",
            "Uncle Victor",
            "The young pilot",
            "Her best friend",
            "One lazy cat",
        ];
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
            "looks at the queen",
            "jumps over the box",
        ];
        let texts = subjects
            .iter()
            .flat_map(|s| deeds.map(|d| format!("{s} {d}")));
        let sample = |(seed, text): (usize, String)| Sample {
            strokes: other(written(m, &text, seed as u64)),
            text,
            checked: false,
        };
        texts.enumerate().map(sample).collect()
    }

    /// Always 4 of the samples in one line.
    fn long_lines(samples: &[Sample]) -> Vec<Sample> {
        let join = |four: &[Sample]| {
            let mut strokes = Strokes::new();
            for sample in four {
                let end = if strokes.is_empty() {
                    0.0
                } else {
                    width(&strokes) + 1.0
                };
                let mut next = sample.strokes.clone();
                next.iter_mut().flatten().for_each(|p| p[0] += end);
                strokes.extend(next);
            }
            Sample {
                text: four
                    .iter()
                    .map(|s| &s.text[..])
                    .collect::<Vec<_>>()
                    .join(" "),
                strokes,
                checked: false,
            }
        };
        samples.chunks(4).map(join).collect()
    }

    type Strokes = Vec<Vec<[f64; 2]>>;

    fn written(m: &Model, text: &str, seed: u64) -> Strokes {
        let options = Options::default().seed(seed);
        m.write(text, &options, &Control::new()).unwrap().strokes
    }

    /// Slanted by 0.4 and 1.5 times wider.
    fn other(mut strokes: Strokes) -> Strokes {
        for [x, y] in strokes.iter_mut().flatten() {
            *x = 1.5 * *x - 0.4 * *y;
        }
        strokes
    }

    /// How far the writing leans to the right: the middle lean of its nearly
    /// upright pieces, longer ones counting more.
    fn slant(strokes: &Strokes) -> f64 {
        let pieces = strokes.iter().flat_map(|s| s.windows(2));
        let mut leans: Vec<(f64, f64)> = pieces
            .map(|two| [two[1][0] - two[0][0], two[1][1] - two[0][1]])
            .filter(|[x, y]| y.abs() > 0.02 && x.abs() < 1.5 * y.abs())
            .map(|[x, y]| (-x / y, y.abs()))
            .collect();
        leans.sort_by(|a, b| a.0.total_cmp(&b.0));
        let half = leans.iter().map(|l| l.1).sum::<f64>() / 2.0;
        let mut sum = 0.0;
        let middle = leans.iter().find(|l| {
            sum += l.1;
            sum >= half
        });
        middle.unwrap().0
    }

    fn width(strokes: &Strokes) -> f64 {
        let xs = || strokes.iter().flatten().map(|p| p[0]);
        xs().fold(f64::MIN, f64::max) - xs().fold(f64::MAX, f64::min)
    }

    /// The mean slant and width per letter of single words.
    fn look_of(words: &[&str], write: impl Fn(&str, u64) -> Strokes) -> [f64; 2] {
        let all: Vec<Strokes> = (0..).zip(words).map(|(i, w)| write(w, 1000 + i)).collect();
        let count = words.len() as f64;
        let widths = all
            .iter()
            .zip(words)
            .map(|(s, w)| width(s) / w.len() as f64);
        [
            all.iter().map(slant).sum::<f64>() / count,
            widths.sum::<f64>() / count,
        ]
    }

    #[test]
    #[ignore = "needs the real model, and learns for minutes"]
    fn it_learns_another_hand() {
        let (m, _) = real_model();
        let samples = another_hand(&m);
        assert_eq!(samples.len(), 120);
        let control = Control::new();
        let started = Instant::now();
        let (found, seen) = watched(&control, || {
            m.learn("other", &samples, &LearnOptions::default(), &control)
        });
        let Learned { model, report } = found.unwrap();
        println!(
            "{report:?} in {:?}, limit {}",
            started.elapsed(),
            model.pass()
        );
        assert!(seen.is_sorted() && seen.last() == Some(&1.0));

        let words = &WORDS[..20];
        let base = look_of(words, |w, seed| written(&m, w, seed));
        let wanted = look_of(words, |w, seed| other(written(&m, w, seed)));
        let now = look_of(words, |w, seed| written(&model, w, seed));
        println!("slant and width: base {base:?}, wanted {wanted:?}, now {now:?}");
        for i in 0..2 {
            assert!((now[i] - wanted[i]).abs() < (now[i] - base[i]).abs(), "{i}");
        }
        let Readable { passed, tries } = report.readable;
        assert!(passed * 10 >= tries * 3, "{passed} of {tries}");
    }

    /// Cancels the `work` after so many seconds and says how long it took to
    /// end. The work says whether it was cancelled.
    fn cancelled_after(seconds: f64, work: impl FnOnce(&Control) -> bool + Send) -> Duration {
        let control = Control::new();
        let (stopped, ended, cancelled) = std::thread::scope(|s| {
            let work = s.spawn(|| (work(&control), Instant::now()));
            std::thread::sleep(Duration::from_secs_f64(seconds));
            assert!(!work.is_finished(), "that was too fast to cancel");
            let cancelled = Instant::now();
            control.cancel();
            let (stopped, ended) = work.join().unwrap();
            (stopped, ended, cancelled)
        });
        assert!(stopped);
        let took = ended - cancelled;
        assert!(took < Duration::from_secs(1), "{took:?}");
        took
    }

    #[test]
    #[ignore = "needs the real model, and measures"]
    fn cancel_ends_soon_with_the_real_model() {
        let (m, _) = real_model();
        let mut samples = another_hand(&m);
        // The first ones are so long that they show whether a single line can
        // be stopped.
        samples.splice(..0, long_lines(&samples));
        samples.iter_mut().for_each(|s| s.checked = true);
        for seconds in [0.05, 1.0, 2.0, 3.0, 5.0, 12.0, 20.0, 40.0] {
            let took = cancelled_after(seconds, |control| {
                let found = m.learn("mine", &samples, &LearnOptions::default(), control);
                found.err() == Some(TrainError::Cancelled)
            });
            println!("cancelled after {seconds} s, ended {took:?} later");
        }
        // While the words of a round are written.
        for seconds in [0.05, 0.5, 1.0, 2.0] {
            let took = cancelled_after(seconds, |control| {
                let stage = control.whole(MOST_WORDS);
                m.count_readable(10, &stage).is_none()
            });
            println!("words cancelled after {seconds} s, ended {took:?} later");
        }
    }
}
