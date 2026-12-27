//! How one network learns: round after round, until it does not get better.

use super::TrainError;
use super::adam::Adam;
use super::learn::{Lines, Run, Step, mixed};
use super::reader;
use super::sample::Line;
use super::weights::Weights;
use super::writer::{self, Reward};
use crate::model::Model;
use crate::net::Rng;

/// What mixes the lines of each network, so that no random numbers are used
/// twice. See [`Run::seed_for`].
const MIX_READER: u64 = 2;
const MIX_WRITER: u64 = 3;
/// How many lines make one step of the weights.
const BATCH: usize = 16;
/// How much the lifts count in the loss of the writer. From Ductus.
const LIFT_WEIGHT: f32 = 8.0;
/// The rate falls to this share of the first one.
const LAST_RATE: f64 = 0.1;

/// How a network learns.
pub(crate) struct Course {
    /// How many times it sees all lines at most.
    pub(crate) rounds: usize,
    /// It stops after so many rounds without a better one.
    patience: usize,
    /// The first rate of Adam.
    rate: f64,
    /// The longest gradient.
    limit: f32,
}

pub(crate) const READER: Course = Course {
    rounds: 6,
    // Never stops early.
    patience: 6,
    rate: 4e-4,
    limit: 5.0,
};
pub(crate) const WRITER: Course = Course {
    rounds: 30,
    patience: 3,
    rate: 2e-4,
    limit: 10.0,
};

#[derive(Clone, Copy)]
pub(crate) enum Network<'a> {
    Reader,
    /// With the reward for readable writing, if there is one.
    Writer(Option<&'a Reward>),
}

/// How badly a network does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Loss {
    /// All that the network learns to make small. It chooses the best round.
    pub(crate) whole: f64,
    /// The same without the reward, so that it can be compared with a
    /// training that has another reward or none.
    pub(crate) plain: f64,
}

impl Network<'_> {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Network::Reader => "reader",
            Network::Writer(_) => "writer",
        }
    }

    /// How it learns, its step and what mixes its lines.
    fn plan(self) -> (Course, Step, u64) {
        match self {
            Network::Reader => (READER, Step::Reader, MIX_READER),
            Network::Writer(_) => (WRITER, Step::Writer, MIX_WRITER),
        }
    }

    /// The gradient of a batch.
    fn gradient(self, w: &Weights, batch: &[&Line], run: &Run) -> Result<Weights, TrainError> {
        let mut g = w.zeros_like();
        let (threads, stop) = (run.threads, &run.control.stop);
        let done = match self {
            Network::Reader => reader::learn_step(w, batch, threads, stop, &mut g).is_some(),
            Network::Writer(reward) => {
                writer::learn_step(w, batch, LIFT_WEIGHT, reward, threads, stop, &mut g).is_some()
            }
        };
        if done {
            Ok(g)
        } else {
            Err(TrainError::Cancelled)
        }
    }

    /// How badly it does with `lines`. Infinite when one of them has no loss.
    fn loss(self, w: &Weights, lines: &[&Line], run: &Run) -> Result<Loss, TrainError> {
        let (threads, stop) = (run.threads, &run.control.stop);
        let mean = |found: reader::Loss| {
            if found.lines == lines.len() {
                found.mean
            } else {
                f64::INFINITY
            }
        };
        let loss = match self {
            Network::Reader => reader::loss(w, lines, threads, stop).map(|found| Loss {
                whole: mean(found),
                plain: mean(found),
            }),
            Network::Writer(reward) => writer::loss(w, lines, reward, threads, stop).map(|found| {
                let lift = f64::from(LIFT_WEIGHT) * found.lift;
                let plain = (found.pen + lift) / found.points as f64;
                let reading = reward.zip(found.reading);
                let reading = reading.map_or(0.0, |(r, l)| f64::from(r.weight) * mean(l));
                Loss {
                    whole: plain + reading,
                    plain,
                }
            }),
        };
        loss.ok_or(TrainError::Cancelled)
    }
}

/// Teaches a network of `m` the `lines`.
pub(crate) fn train(
    network: Network,
    m: &Model,
    lines: &Lines,
    run: &Run,
) -> Result<Kept<Weights>, TrainError> {
    let (course, of, mix) = network.plan();
    let held: Vec<&Line> = lines.held.iter().collect();
    let count = course.rounds * lines.learn.len() + (course.rounds + 1) * held.len();
    let stage = run.stage(of, count);
    let start = Weights::of(m, network.name());
    let mut adam = Adam::new(&start);
    let steps = course.rounds * lines.learn.len().div_ceil(BATCH);
    let mut step = 0;

    let loss = |w: &Weights| {
        let found = network.loss(w, &held, run)?;
        stage.add(held.len());
        Ok(found)
    };
    let round = |w: &mut Weights, round: usize| {
        let seed = Rng::derive(run.seed_for(mix), round as u64);
        for batch in &batches(lines, seed) {
            let g = network.gradient(w, batch, run)?;
            let rate = rate(course.rate, step, steps);
            step += 1;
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

/// The lines to learn from in one round, in an order the `seed` gives. Never
/// those that are held back.
fn batches(lines: &Lines, seed: u64) -> Vec<Vec<&Line>> {
    let order = mixed(lines.learn.len(), seed);
    let batch = |of: &[usize]| of.iter().map(|i| &lines.learn[*i]).collect();
    order.chunks(BATCH).map(batch).collect()
}

/// The rate of one of `steps` steps: it falls evenly.
fn rate(first: f64, step: usize, steps: usize) -> f32 {
    let done = step as f64 / (steps - 1).max(1) as f64;
    (first * (1.0 - (1.0 - LAST_RATE) * done)) as f32
}

/// The best weights of all rounds.
#[derive(Debug)]
pub(crate) struct Kept<W> {
    pub(crate) weights: W,
    /// The loss of the weights at the start, and of these.
    pub(crate) before: Loss,
    pub(crate) after: Loss,
    /// How many rounds there were.
    pub(crate) rounds: usize,
}

impl<W> Kept<W> {
    /// An error when no round was better than the start.
    pub(crate) fn check_gain(self) -> Result<Self, TrainError> {
        if self.after.whole < self.before.whole {
            Ok(self)
        } else {
            Err(TrainError::NoGain)
        }
    }
}

/// Goes through the rounds of a course and keeps the weights with the lowest
/// whole `loss`, which can be those of the `start`. A loss that is not finite
/// never wins.
fn keep_best<W: Clone>(
    course: &Course,
    start: W,
    loss: impl Fn(&W) -> Result<Loss, TrainError>,
    mut round: impl FnMut(&mut W, usize) -> Result<(), TrainError>,
) -> Result<Kept<W>, TrainError> {
    let finite = |v: f64| if v.is_finite() { v } else { f64::INFINITY };
    let loss = |w: &W| {
        loss(w).map(|found| Loss {
            whole: finite(found.whole),
            plain: finite(found.plain),
        })
    };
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
        if found.whole < kept.after.whole {
            best = kept.rounds;
            kept.after = found;
            kept.weights = now.clone();
        }
    }
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_have_every_line_to_learn_from_once() {
        // Each line is known by its text.
        let line = |i: usize| Line {
            text: vec![i],
            steps: Vec::new(),
        };
        let lines = Lines {
            learn: (0..40).map(line).collect(),
            held: (40..45).map(line).collect(),
        };
        let texts = |seed| -> Vec<Vec<usize>> {
            let text = |batch: &Vec<&Line>| batch.iter().map(|l| l.text[0]).collect();
            batches(&lines, seed).iter().map(text).collect()
        };
        let first = texts(1);
        assert_eq!(first.iter().map(Vec::len).collect::<Vec<_>>(), [16, 16, 8]);
        let mut all = first.concat();
        all.sort();
        assert_eq!(all, (0..40).collect::<Vec<_>>());
        assert_eq!(texts(1), first);
        assert_ne!(texts(2), first);
    }

    /// A loss without a reward.
    fn plain(v: f64) -> Loss {
        Loss { whole: v, plain: v }
    }

    /// Goes through made-up losses, the first is the one before any round.
    /// The weights are the number of the round.
    fn rounds(losses: &[f64]) -> Kept<usize> {
        rounds_of(&losses.iter().map(|v| plain(*v)).collect::<Vec<_>>())
    }

    fn rounds_of(losses: &[Loss]) -> Kept<usize> {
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
        assert_eq!((found.before, found.after), (plain(6.0), plain(3.0)));
    }

    #[test]
    fn the_whole_loss_chooses_the_round_and_the_gain() {
        let loss = |whole, plain| Loss { whole, plain };
        let losses = [
            loss(9.0, 2.0),
            loss(8.0, 1.0),
            loss(7.0, 3.0),
            loss(7.5, 0.5),
            loss(7.5, 0.5),
            loss(7.5, 0.5),
        ];
        let found = rounds_of(&losses).check_gain().unwrap();
        assert_eq!((found.rounds, found.weights), (5, 2));
        assert_eq!((found.before, found.after), (losses[0], losses[2]));
    }

    #[test]
    fn a_loss_that_is_not_a_number_never_wins() {
        let bad = [f64::NAN, f64::NEG_INFINITY, f64::INFINITY];
        let found = rounds(&[2.0, bad[0], bad[1], 1.0, bad[0], bad[1], bad[2]]);
        assert_eq!(
            (found.rounds, found.weights, found.after),
            (6, 3, plain(1.0))
        );
        let found = rounds(&[2.0, bad[0], bad[1], bad[2]]);
        assert_eq!((found.weights, found.after), (0, plain(2.0)));
        let found = rounds(&[bad[0], 5.0, 6.0, 6.0, 6.0]);
        assert_eq!((found.weights, found.after), (1, plain(5.0)));
    }

    #[test]
    fn the_last_planned_round_ends_it() {
        let losses: Vec<f64> = (0..40).map(|i| -f64::from(i)).collect();
        assert_eq!(rounds(&losses).rounds, 30);
        // The reader goes through all its rounds.
        let loss = |round: &usize| Ok(plain(*round as f64));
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
            before: plain(2.0),
            after: plain(after),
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
}
