//! Learning a handwriting: from text and pen strokes to a model that writes
//! in that hand. Nobody decides anything in between, numbers do.

use super::adam::Adam;
use super::judge::{Limits, judge_lines};
use super::sample::{Line, Prepared, Scale, prepare};
use super::weights::Weights;
use super::{Sample, TrainError, Verdict, reader, writer};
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
/// How many lines make one step of the weights.
const BATCH: usize = 16;
/// How much the lifts count in the loss of the writer. From Ductus.
const LIFT_WEIGHT: f32 = 8.0;
/// The rate falls to this share of the first one.
const LAST_RATE: f64 = 0.1;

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
}

/// A model that writes in the hand of the samples.
#[derive(Debug)]
pub struct Learned {
    /// The new model.
    pub model: Model,
    /// How the learning went.
    pub report: Report,
}

/// How the learning went. Samples that nothing can learn from are not in any
/// of the numbers; [`Model::judge`] says why.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// How many lines the model learned from or was tested with.
    pub used: usize,
    /// How many lines were left out because their text may be wrong. A person
    /// can look at them, see [`Sample::checked`].
    pub ask: usize,
    /// How many lines were left out because their text is wrong.
    pub dropped: usize,
    /// How many rounds the network that writes learned.
    pub rounds: usize,
    /// How badly the model wrote this hand at the start: the loss for each
    /// point of the lines that were held back. Lower is better, and it can
    /// be below zero.
    pub before: f64,
    /// The same for the new model.
    pub after: f64,
    /// How many of its test words can be read.
    pub readable: Readable,
}

impl Model {
    /// Learns to write as in the `samples`, starting from this model, which
    /// stays as it is. The new one is called `name`. All samples must have
    /// the same unit.
    ///
    /// It takes minutes and uses many cores; `control` tells another thread
    /// how far it is, and stops it.
    pub fn learn(
        &self,
        name: &str,
        samples: &[Sample],
        options: &LearnOptions,
        control: &Control,
    ) -> Result<Learned, TrainError> {
        learn_with(self, name, samples, options, control, measure)
    }
}

/// The steps of learning, in their order. `measure` is the last one.
fn learn_with(
    base: &Model,
    name: &str,
    samples: &[Sample],
    options: &LearnOptions,
    control: &Control,
    measure: impl FnOnce(Model, &Run) -> Result<(Model, Readable), TrainError>,
) -> Result<Learned, TrainError> {
    let prepared: Vec<Prepared> = samples
        .iter()
        .filter_map(|s| prepare(base, s).ok())
        .collect();
    let mut run = Run::new(options, control, prepared.len());

    let (good, unsure) = judge(base, &prepared, &mut run)?;
    let scale = Scale::of(&good);
    let mut lines = Lines::default();
    lines.add(on_scale(&scale, &good), run.seed_for(HOLD_BACK));
    let m = learn_to_read(base, name, &scale, &lines, &run)?;
    let left_out = judge_again(&m, &unsure, &scale, &mut lines, &mut run)?;
    let (m, writer) = learn_to_write(&m, &lines, &run)?;
    let m = set_limit(m, &lines.held, &run)?;
    let (model, readable) = measure(m, &run)?;
    control.finish();

    let count = |verdict| left_out.iter().filter(|v| **v == verdict).count();
    let report = Report {
        used: lines.learn.len() + lines.held.len(),
        ask: count(Verdict::Ask),
        dropped: count(Verdict::Drop),
        rounds: writer.rounds,
        before: writer.before,
        after: writer.after,
        readable,
    };
    Ok(Learned { model, report })
}

/// Step 1: the lines whose text is right, and all others.
fn judge<'a>(
    base: &Model,
    lines: &'a [Prepared],
    run: &mut Run,
) -> Result<(Vec<&'a Prepared>, Vec<&'a Prepared>), TrainError> {
    let lines: Vec<&Prepared> = lines.iter().collect();
    // The unit of the strokes is unknown, so not the scale of the model.
    let scale = Scale::of(&lines);
    let stage = run.stage(Step::Judge, lines.len());
    let judged = judge_lines(base, &lines, &scale, Limits::FIRST, run.threads, stage)?;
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
        .map_err(|_| TrainError::Unreadable)
}

/// Step 3: looks again at the `unsure` lines, with the reader that knows the
/// hand now. The good ones join the `lines`. Gives the verdicts of the others.
fn judge_again(
    m: &Model,
    unsure: &[&Prepared],
    scale: &Scale,
    lines: &mut Lines,
    run: &mut Run,
) -> Result<Vec<Verdict>, TrainError> {
    let stage = run.stage(Step::JudgeAgain, unsure.len());
    let judged = judge_lines(m, unsure, scale, Limits::AGAIN, run.threads, stage)?;
    let (mut good, mut left_out) = (Vec::new(), Vec::new());
    for (line, judged) in unsure.iter().zip(judged) {
        if judged.verdict == Verdict::Use {
            good.push(*line);
        } else {
            left_out.push(judged.verdict);
        }
    }
    run.used += good.len();
    lines.add(on_scale(scale, &good), run.seed_for(HOLD_BACK_AGAIN));
    Ok(left_out)
}

/// Step 4: the model whose writer has learned the hand, and how that went.
fn learn_to_write(
    m: &Model,
    lines: &Lines,
    run: &Run,
) -> Result<(Model, Kept<Weights>), TrainError> {
    let learned = train(Network::Writer, m, lines, run)?.check_gain()?;
    let m = learned.weights.put_into(m);
    Ok((m.map_err(|_| TrainError::Unreadable)?, learned))
}

/// Step 5: a try can be read when it reads as well as this person's own lines.
fn set_limit(m: Model, held: &[Line], run: &Run) -> Result<Model, TrainError> {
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
    Ok(m.with_pass(limit))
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
const MIX_READER: u64 = 2;
const MIX_WRITER: u64 = 3;

/// What all steps need to know.
struct Run<'a> {
    seed: u64,
    threads: usize,
    control: &'a Control,
    /// How many lines there are, and how many of them are learned from.
    all: usize,
    used: usize,
}

#[derive(Debug, Clone, Copy)]
enum Step {
    Judge,
    Reader,
    JudgeAgain,
    Writer,
    Limit,
    Measure,
}

impl Step {
    const ALL: [Step; 6] = [
        Step::Judge,
        Step::Reader,
        Step::JudgeAgain,
        Step::Writer,
        Step::Limit,
        Step::Measure,
    ];
}

impl<'a> Run<'a> {
    fn new(options: &LearnOptions, control: &'a Control, all: usize) -> Run<'a> {
        // Fine enough for many steps, and it fits in 32 bits.
        control.start(1_000_000_000);
        let cores = || std::thread::available_parallelism().map_or(1, usize::from);
        Run {
            seed: options.seed,
            threads: options.threads.unwrap_or_else(cores),
            control,
            all,
            // The best guess until they are judged.
            used: all,
        }
    }

    fn seed_for(&self, what: u64) -> u64 {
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
            Step::Writer => WRITER.rounds as f64 * used,
            Step::Limit => LIMIT_TIME * used / HELD_BACK as f64,
            Step::Measure => WORD_TIME * MOST_WORDS as f64,
        }
    }

    /// The part of the progress for a step that counts to `count`.
    fn stage(&self, step: Step, count: usize) -> Stage<'a> {
        let open = Step::ALL[step as usize..].iter().map(|s| self.time(*s));
        let share = self.time(step) / open.sum::<f64>();
        self.control.stage(count, share)
    }
}

/// How long it takes to judge a line, to learn to read it once, to find its
/// score for the limit and to write a word. Measured with the Ductus model
/// and 120 lines: the writer learned from a line in 66 ms.
const JUDGE_TIME: f64 = 0.6;
const READER_TIME: f64 = 0.7;
const LIMIT_TIME: f64 = 0.4;
const WORD_TIME: f64 = 0.7;

/// The lines to learn from, and those that are only looked at to see whether
/// the learning helps. They are the same for both networks.
#[derive(Default)]
struct Lines {
    learn: Vec<Line>,
    held: Vec<Line>,
}

impl Lines {
    /// Adds lines and holds back some of them. The others stay where they are.
    fn add(&mut self, lines: Vec<Line>, seed: u64) {
        let (learn, held) = hold_back(lines.len(), seed);
        let pick = |of: Vec<usize>| of.into_iter().map(|i| lines[i].clone());
        self.learn.extend(pick(learn));
        self.held.extend(pick(held));
    }
}

fn on_scale(scale: &Scale, lines: &[&Prepared]) -> Vec<Line> {
    lines.iter().map(|line| Line::new(scale, line)).collect()
}

/// The numbers up to `count`, split into those to learn from and those that
/// are held back.
fn hold_back(count: usize, seed: u64) -> (Vec<usize>, Vec<usize>) {
    let mut held = mixed(count, seed);
    let learn = held.split_off(count / HELD_BACK);
    (learn, held)
}

/// The numbers up to `count` in an order the `seed` gives.
fn mixed(count: usize, seed: u64) -> Vec<usize> {
    let mut rng = Rng::new(seed);
    let mut all: Vec<usize> = (0..count).collect();
    for i in (1..count).rev() {
        all.swap(i, (rng.uniform() * (i + 1) as f64) as usize);
    }
    all
}

/// How a network learns.
struct Course {
    /// How many times it sees all lines at most.
    rounds: usize,
    /// It stops after so many rounds without a better one.
    patience: usize,
    /// The first rate of Adam.
    rate: f64,
    /// The longest gradient.
    limit: f32,
}

const READER: Course = Course {
    rounds: 6,
    // Never stops early.
    patience: 6,
    rate: 4e-4,
    limit: 5.0,
};
const WRITER: Course = Course {
    rounds: 30,
    patience: 3,
    rate: 2e-4,
    limit: 10.0,
};

#[derive(Clone, Copy)]
enum Network {
    Reader,
    Writer,
}

impl Network {
    fn name(self) -> &'static str {
        match self {
            Network::Reader => "reader",
            Network::Writer => "writer",
        }
    }

    /// How it learns, its step and what mixes its lines.
    fn plan(self) -> (Course, Step, u64) {
        match self {
            Network::Reader => (READER, Step::Reader, MIX_READER),
            Network::Writer => (WRITER, Step::Writer, MIX_WRITER),
        }
    }

    /// The gradient of a batch.
    fn gradient(self, w: &Weights, batch: &[&Line], run: &Run) -> Result<Weights, TrainError> {
        let mut g = w.zeros_like();
        let (threads, stop) = (run.threads, &run.control.stop);
        let done = match self {
            Network::Reader => reader::learn_step(w, batch, threads, stop, &mut g).is_some(),
            Network::Writer => {
                writer::learn_step(w, batch, LIFT_WEIGHT, threads, stop, &mut g).is_some()
            }
        };
        if done {
            Ok(g)
        } else {
            Err(TrainError::Cancelled)
        }
    }

    /// How badly it does with `lines`. Infinite when one of them has no loss.
    fn loss(self, w: &Weights, lines: &[&Line], run: &Run) -> Result<f64, TrainError> {
        let (threads, stop) = (run.threads, &run.control.stop);
        let loss = match self {
            Network::Reader => reader::loss(w, lines, threads, stop).map(|found| {
                if found.lines == lines.len() {
                    found.mean
                } else {
                    f64::INFINITY
                }
            }),
            Network::Writer => writer::loss(w, lines, threads, stop).map(|found| {
                (found.pen + f64::from(LIFT_WEIGHT) * found.lift) / found.points as f64
            }),
        };
        loss.ok_or(TrainError::Cancelled)
    }
}

/// Teaches a network of `m` the `lines`.
fn train(
    network: Network,
    m: &Model,
    lines: &Lines,
    run: &Run,
) -> Result<Kept<Weights>, TrainError> {
    let (course, step, mix) = network.plan();
    let held: Vec<&Line> = lines.held.iter().collect();
    let count = course.rounds * lines.learn.len() + (course.rounds + 1) * held.len();
    let stage = run.stage(step, count);
    let start = Weights::of(m, network.name());
    let mut adam = Adam::new(&start);
    let batches = lines.learn.len().div_ceil(BATCH);

    let loss = |w: &Weights| {
        let found = network.loss(w, &held, run)?;
        stage.add(held.len());
        Ok(found)
    };
    let round = |w: &mut Weights, round: usize| {
        let order = mixed(
            lines.learn.len(),
            Rng::derive(run.seed_for(mix), round as u64),
        );
        for (i, batch) in order.chunks(BATCH).enumerate() {
            let batch: Vec<&Line> = batch.iter().map(|i| &lines.learn[*i]).collect();
            let g = network.gradient(w, &batch, run)?;
            let rate = rate(course.rate, round * batches + i, course.rounds * batches);
            // A gradient that is not finite changes nothing.
            adam.step(w, &g, rate, course.limit);
            stage.add(batch.len());
        }
        Ok(())
    };
    let kept = keep_best(&course, start, loss, round)?;
    stage.finish();
    Ok(kept)
}

/// The rate of one of `steps` steps: it falls evenly.
fn rate(first: f64, step: usize, steps: usize) -> f32 {
    let done = step as f64 / (steps - 1).max(1) as f64;
    (first * (1.0 - (1.0 - LAST_RATE) * done)) as f32
}

/// The best weights of all rounds.
#[derive(Debug)]
struct Kept<W> {
    weights: W,
    /// The loss of the weights at the start, and of these.
    before: f64,
    after: f64,
    /// How many rounds there were.
    rounds: usize,
}

impl<W> Kept<W> {
    /// An error when no round was better than the start.
    fn check_gain(self) -> Result<Self, TrainError> {
        if self.after < self.before {
            Ok(self)
        } else {
            Err(TrainError::NoGain)
        }
    }
}

/// Goes through the rounds of a course and keeps the weights with the lowest
/// `loss`, which can be those of the `start`. A loss that is not finite never
/// wins.
fn keep_best<W: Clone>(
    course: &Course,
    start: W,
    loss: impl Fn(&W) -> Result<f64, TrainError>,
    mut round: impl FnMut(&mut W, usize) -> Result<(), TrainError>,
) -> Result<Kept<W>, TrainError> {
    let loss = |w: &W| loss(w).map(|v| if v.is_finite() { v } else { f64::INFINITY });
    let before = loss(&start)?;
    let mut now = start.clone();
    let mut kept = Kept {
        weights: start,
        before,
        after: before,
        rounds: 0,
    };
    let mut best = 0;
    while kept.rounds < course.rounds && kept.rounds < best + course.patience {
        round(&mut now, kept.rounds)?;
        kept.rounds += 1;
        let found = loss(&now)?;
        if found < kept.after {
            best = kept.rounds;
            kept.after = found;
            kept.weights = now.clone();
        }
    }
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::line::Options;
    use crate::measure::WORDS;
    use crate::testing::{real_model, tiny};
    use crate::train::testing::wavy_line;

    /// Lines the tiny model can learn from. Its reader reads nothing, so a
    /// person has checked them.
    fn good(count: usize) -> Vec<Sample> {
        let sample = |seed: usize| {
            let mut at = [0.0, 0.0];
            let line = wavy_line(4, 60, seed as u64);
            let stroke = line.steps.iter().map(|step| {
                at = [at[0] + f64::from(step[0]), at[1] + f64::from(step[1])];
                at
            });
            Sample {
                text: ["abca", "cab.", "bcb a", "ca.ba"][seed % 4].into(),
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
        let learned = learn_with(&tiny(), "mine", samples, options, &control, measure);
        assert_eq!(control.progress(), 1.0);
        learned.unwrap()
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
        let (learn, held) = hold_back(50, 3);
        assert_eq!((learn.len(), held.len()), (45, 5));
        let mut all = [&learn[..], &held].concat();
        all.sort();
        assert_eq!(all, (0..50).collect::<Vec<_>>());
        assert_eq!(hold_back(50, 3), (learn, held.clone()));
        assert_ne!(hold_back(50, 4).1, held);
    }

    #[test]
    fn lines_that_join_do_not_change_the_others() {
        // Each line is known by its text.
        let line = |i: usize| Line {
            text: vec![i],
            steps: Vec::new(),
        };
        let texts = |lines: &[Line]| lines.iter().map(|l| l.text[0]).collect::<Vec<_>>();
        let mut lines = Lines::default();
        lines.add((0..60).map(line).collect(), 1);
        let (learn, held) = (texts(&lines.learn), texts(&lines.held));
        lines.add((60..90).map(line).collect(), 2);
        assert_eq!((lines.learn.len(), lines.held.len()), (81, 9));
        assert_eq!(texts(&lines.learn)[..54], learn);
        assert_eq!(texts(&lines.held)[..6], held);
        let mut all = [texts(&lines.learn), texts(&lines.held)].concat();
        all.sort();
        assert_eq!(all, (0..90).collect::<Vec<_>>());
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
        let left_out = judge_again(&m, &unsure, &scale, &mut lines, &mut run).unwrap();
        assert_eq!(left_out, [Verdict::Drop]);
        assert_eq!((lines.learn.len(), lines.held.len()), (18, 2));
        assert_eq!(run.used, 80);
    }

    /// Goes through made-up losses, the first is the one before any round.
    /// The weights are the number of the round.
    fn rounds(losses: &[f64]) -> Kept<usize> {
        let loss = |round: &usize| Ok(losses[*round]);
        let next = |w: &mut usize, round: usize| {
            assert_eq!(*w, round);
            *w += 1;
            Ok(())
        };
        keep_best(&WRITER, 0, loss, next).unwrap()
    }

    #[test]
    fn the_best_round_is_kept() {
        let found = rounds(&[6.0, 5.0, 4.0, 3.0, 3.1, 3.2, 3.3, 1.0]);
        assert_eq!((found.rounds, found.weights), (6, 3));
        assert_eq!((found.before, found.after), (6.0, 3.0));
    }

    #[test]
    fn a_loss_that_is_not_a_number_never_wins() {
        let bad = [f64::NAN, f64::NEG_INFINITY, f64::INFINITY];
        let found = rounds(&[2.0, bad[0], bad[1], 1.0, bad[0], bad[1], bad[2]]);
        assert_eq!((found.rounds, found.weights, found.after), (6, 3, 1.0));
        let found = rounds(&[2.0, bad[0], bad[1], bad[2]]);
        assert_eq!((found.weights, found.after), (0, 2.0));
        let found = rounds(&[bad[0], 5.0, 6.0, 6.0, 6.0]);
        assert_eq!((found.weights, found.after), (1, 5.0));
    }

    #[test]
    fn the_last_planned_round_ends_it() {
        let losses: Vec<f64> = (0..40).map(|i| -f64::from(i)).collect();
        assert_eq!(rounds(&losses).rounds, 30);
        // The reader goes through all its rounds.
        let loss = |round: &usize| Ok(*round as f64);
        let next = |w: &mut usize, _| {
            *w += 1;
            Ok(())
        };
        assert_eq!(keep_best(&READER, 0, loss, next).unwrap().rounds, 6);
    }

    #[test]
    fn no_better_round_is_no_gain() {
        let kept = |weights, after| Kept {
            weights,
            before: 2.0,
            after,
            rounds: 3,
        };
        assert!(
            kept(1, 2.0)
                .check_gain()
                .is_err_and(|e| e == TrainError::NoGain)
        );
        assert_eq!(kept(1, 1.9).check_gain().unwrap().weights, 1);
    }

    #[test]
    fn the_rate_falls_evenly_to_a_tenth() {
        let found = [0, 50, 100].map(|step| rate(2e-4, step, 101));
        for (found, expected) in found.into_iter().zip([2e-4, 1.1e-4, 2e-5]) {
            assert!((found / expected - 1.0).abs() < 1e-5, "{found} {expected}");
        }
        assert_eq!(rate(1.0, 0, 1), 1.0);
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
        assert_eq!((report.used, report.ask, report.dropped), (60, 0, 0));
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
    fn lines_that_are_not_good_are_counted() {
        let mut samples = good(56);
        samples[5].checked = false;
        samples[9].text = "ab".into();
        // Too few points for the letters.
        samples[7].strokes[0].truncate(3);
        let report = learn(&samples, &LearnOptions::default().threads(2)).report;
        assert_eq!((report.used, report.ask + report.dropped), (53, 2));
        assert!(report.dropped >= 1);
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

    #[test]
    fn cancel_ends_soon() {
        let m = tiny();
        let write = || m.write("abc a", &Options::default(), &Control::new());
        let before = write().unwrap();
        cancelled_after(&m, &good(2000), Duration::from_millis(50));
        assert_eq!(write().unwrap(), before);
    }

    /// Learns, cancels after this time and says how long it took to end.
    fn cancelled_after(m: &Model, samples: &[Sample], time: Duration) -> Duration {
        let control = Control::new();
        let (found, ended, cancelled) = std::thread::scope(|s| {
            let learning = s.spawn(|| {
                let found = m.learn("mine", samples, &LearnOptions::default(), &control);
                (found, Instant::now())
            });
            std::thread::sleep(time);
            assert!(!learning.is_finished(), "that was too fast to cancel");
            let cancelled = Instant::now();
            control.cancel();
            let (found, ended) = learning.join().unwrap();
            (found, ended, cancelled)
        });
        assert_eq!(found.err(), Some(TrainError::Cancelled));
        let took = ended - cancelled;
        assert!(took < Duration::from_secs(1), "{took:?}");
        took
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
            let took = cancelled_after(&m, &samples, Duration::from_secs_f64(seconds));
            println!("cancelled after {seconds} s, ended {took:?} later");
        }
    }
}
