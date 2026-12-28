//! How one network learns: round after round, until it does not get better.

use super::TrainError;
use super::adam::Adam;
use super::learn::{Lines, Run, Step, WORDS_OF_A_LINE, mixed};
use super::reader;
use super::sample::Line;
use super::weights::Weights;
use super::writer::{self, Reward};
use crate::control::Stage;
use crate::measure::{MOST_WORDS, Readable};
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

/// About how many of the last rounds are in the average of the writer. Its last
/// weights write much better or worse from one round to the next, though the
/// loss hardly changes. Their average is steady.
const AVERAGE_ROUNDS: usize = 6;

/// Enough can be read after a round of the writer when it is at least one of so
/// many words: half of them. The longer it learns, the closer it comes to the
/// hand and the less can be read, so the best one is near this point.
const READABLE_ONE_OF: usize = 2;
/// It ends after so many rounds in a row in which less can be read. One alone
/// can be bad luck.
const LOW_ROUNDS: usize = 2;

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
    /// About how many rounds are in the average of the weights, which is what
    /// is judged and kept. Without it that is the last weights.
    average: Option<usize>,
}

impl Course {
    /// How far the kept weights go to the last ones after each step, when a
    /// round has so many `steps`.
    fn share(&self, steps: usize) -> f32 {
        let window = self.average.map_or(1, |rounds| rounds * steps);
        1.0 / window.max(1) as f32
    }
}

pub(crate) const READER: Course = Course {
    rounds: 6,
    // Never stops early.
    patience: 6,
    rate: 4e-4,
    limit: 5.0,
    average: None,
};
pub(crate) const WRITER: Course = Course {
    rounds: 30,
    patience: 3,
    rate: 2e-4,
    limit: 10.0,
    average: Some(AVERAGE_ROUNDS),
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

impl Loss {
    /// A loss that is not finite is the highest one.
    fn or_infinite(self) -> Loss {
        let finite = |v: f64| if v.is_finite() { v } else { f64::INFINITY };
        Loss {
            whole: finite(self.whole),
            plain: finite(self.plain),
        }
    }
}

impl Network<'_> {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Network::Reader => "reader",
            Network::Writer(_) => "writer",
        }
    }

    /// How it learns.
    fn course(self) -> Course {
        match self {
            Network::Reader => READER,
            Network::Writer(_) => WRITER,
        }
    }

    /// How many words it writes after each round.
    fn words(self) -> usize {
        match self {
            Network::Reader => 0,
            Network::Writer(_) => MOST_WORDS,
        }
    }

    /// Its step and what mixes its lines.
    fn plan(self) -> (Step, u64) {
        match self {
            Network::Reader => (Step::Reader, MIX_READER),
            Network::Writer(_) => (Step::Writer, MIX_WRITER),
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

    /// How many words `m` can write with these weights so that they can be
    /// read, each a step of `stage`. `None` for the network that reads.
    fn readable(
        self,
        w: &Weights,
        m: &Model,
        threads: usize,
        stage: &Stage,
    ) -> Result<Option<Readable>, TrainError> {
        // A model with weights that are not finite writes nothing.
        let m = match self {
            Network::Reader => return Ok(None),
            Network::Writer(_) => w.put_into(m).ok(),
        };
        let count = |m: Model| m.count_readable(threads, stage);
        let found = m.map(|m| count(m).ok_or(TrainError::Cancelled));
        found.transpose()
    }
}

/// Teaches a network of `m` the `lines`.
pub(crate) fn train(
    network: Network,
    m: &Model,
    lines: &Lines,
    run: &Run,
) -> Result<Kept<Weights>, TrainError> {
    go_through(&network.course(), network, m, lines, run)
}

fn go_through(
    course: &Course,
    network: Network,
    m: &Model,
    lines: &Lines,
    run: &Run,
) -> Result<Kept<Weights>, TrainError> {
    let (of, mix) = network.plan();
    let held: Vec<&Line> = lines.held.iter().collect();
    // The steps are as long as a word.
    let count = course.rounds * lines.learn.len() + (course.rounds + 1) * held.len();
    let count = WORDS_OF_A_LINE * count + course.rounds * network.words();
    let stage = run.stage(of, count);
    let start = Weights::of(m, network.name());
    let mut adam = Adam::new(&start);
    let steps_of_round = lines.learn.len().div_ceil(BATCH);
    let steps = course.rounds * steps_of_round;
    let mut step = 0;
    let mut now = start.clone();
    // What is judged and kept. Learning always goes on from the last weights.
    let mut average = start.clone();
    let share = course.share(steps_of_round);

    let loss = |w: &Weights| {
        let found = network.loss(w, &held, run)?;
        stage.add(WORDS_OF_A_LINE * held.len());
        Ok(found)
    };
    let round = |round: usize| {
        let seed = Rng::derive(run.seed_for(mix), round as u64);
        for batch in &batches(lines, seed) {
            let g = network.gradient(&now, batch, run)?;
            let rate = rate(course.rate, step, steps);
            step += 1;
            // A gradient that is not finite changes nothing.
            if adam.step(&mut now, &g, rate, course.limit) {
                average.follow(&now, share);
            }
            stage.add(WORDS_OF_A_LINE * batch.len());
        }
        let found = Judged {
            loss: loss(&average)?,
            readable: network.readable(&average, m, run.threads, &stage)?,
        };
        Ok((average.clone(), found))
    };
    let before = loss(&start)?;
    let kept = keep_best(course, start, before, round)?;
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
    /// How many words can be read with these. Nobody counts them at the start.
    readable: Option<Readable>,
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

/// What a round is judged by.
#[derive(Debug, Clone, Copy)]
struct Judged {
    loss: Loss,
    /// How many of its words can be read, for the network that writes.
    readable: Option<Readable>,
}

/// Whether enough words can be read.
fn is_enough(readable: Option<Readable>) -> bool {
    readable.is_some_and(|r| r.passed * READABLE_ONE_OF >= r.tries)
}

/// Goes through the rounds of a course, each of which gives weights and how
/// they are judged, and keeps the best ones. A round in which enough words can
/// be read is better than any without, then the lowest whole loss decides.
/// Only without enough words the weights of the `start` can be the best.
///
/// It ends when no round gets better, or when once enough could be read and
/// then too little in `LOW_ROUNDS` rounds in a row.
fn keep_best<W>(
    course: &Course,
    start: W,
    before: Loss,
    mut round: impl FnMut(usize) -> Result<(W, Judged), TrainError>,
) -> Result<Kept<W>, TrainError> {
    let before = before.or_infinite();
    let mut kept = Kept {
        weights: start,
        before,
        after: before,
        readable: None,
        rounds: 0,
    };
    let mut best = 0;
    // How many of the last rounds in a row had too few words.
    let mut low = 0;
    while kept.rounds < course.rounds
        && kept.rounds < best + course.patience
        && !(is_enough(kept.readable) && low >= LOW_ROUNDS)
    {
        let (weights, found) = round(kept.rounds)?;
        kept.rounds += 1;
        let loss = found.loss.or_infinite();
        // Without a loss it never wins, whatever can be read.
        let enough = loss.whole.is_finite() && is_enough(found.readable);
        low = if enough { 0 } else { low + 1 };
        let better = if enough == is_enough(kept.readable) {
            loss.whole < kept.after.whole
        } else {
            enough
        };
        if better {
            best = kept.rounds;
            kept.after = loss;
            kept.readable = found.readable;
            kept.weights = weights;
        }
    }
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::Control;
    use crate::testing::{tiny, tiny_with};
    use crate::train::LearnOptions;
    use crate::train::testing::wavy_line;

    /// So many lines to learn from, and 4 held back.
    fn wavy(learn: usize) -> Lines {
        let line = |i: usize| wavy_line(5, 60, i as u64);
        Lines {
            learn: (4..4 + learn).map(line).collect(),
            held: (0..4).map(line).collect(),
        }
    }

    fn learned(course: &Course, network: Network, lines: &Lines) -> Kept<Weights> {
        let control = Control::new();
        let run = Run::new(&LearnOptions::default().threads(2), &control, 50);
        go_through(course, network, &tiny(), lines, &run).unwrap()
    }

    fn bits(w: &Weights) -> Vec<u32> {
        let numbers = w.0.values().flat_map(|t| &t.data);
        numbers.map(|v| v.to_bits()).collect()
    }

    const WRITER_ALONE: Network = Network::Writer(None);

    /// The last weights after one round of two steps, and their average with
    /// this share, step by step as the course should do it.
    fn by_hand(network: Network, lines: &Lines, share: f32) -> [Weights; 2] {
        let (course, control) = (network.course(), Control::new());
        let run = Run::new(&LearnOptions::default().threads(2), &control, 50);
        let mut last = Weights::of(&tiny(), network.name());
        let (mut average, mut adam) = (last.clone(), Adam::new(&last));
        let batches = batches(lines, Rng::derive(run.seed_for(network.plan().1), 0));
        assert_eq!(batches.len(), 2);
        for (step, batch) in batches.iter().enumerate() {
            let g = network.gradient(&last, batch, &run).unwrap();
            if !adam.step(&mut last, &g, rate(course.rate, step, 2), course.limit) {
                continue;
            }
            for (average, last) in average.0.values_mut().zip(last.0.values()) {
                for (average, last) in average.data.iter_mut().zip(&last.data) {
                    *average += share * (last - *average);
                }
            }
        }
        [last, average]
    }

    #[test]
    fn the_writer_keeps_the_average_and_not_the_last_weights() {
        let lines = wavy(20);
        let [last, average] = by_hand(WRITER_ALONE, &lines, 1.0 / 12.0);
        let once = Course {
            rounds: 1,
            ..WRITER
        };
        let kept = learned(&once, WRITER_ALONE, &lines);
        assert_eq!(bits(&kept.weights), bits(&average));
        assert_ne!(bits(&kept.weights), bits(&last));
        // The losses are its own, too.
        let control = Control::new();
        let run = Run::new(&LearnOptions::default().threads(2), &control, 50);
        let held: Vec<&Line> = lines.held.iter().collect();
        let loss = WRITER_ALONE.loss(&average, &held, &run).unwrap();
        assert_eq!(kept.after, loss);
    }

    /// The first step is good, in the second one a line has no numbers.
    #[test]
    fn a_gradient_that_is_not_finite_moves_neither_the_last_weights_nor_the_average() {
        let mut lines = wavy(20);
        let control = Control::new();
        let run = Run::new(&LearnOptions::default(), &control, 50);
        let order = mixed(20, Rng::derive(run.seed_for(MIX_WRITER), 0));
        lines.learn[order[19]].steps[5][0] = f32::NAN;
        let share = 1.0 / 12.0;
        let [last, average] = by_hand(WRITER_ALONE, &lines, share);
        // Only one step, so the average went one share of the way.
        let mut once = Weights::of(&tiny(), "writer");
        assert_ne!(bits(&last), bits(&once));
        once.follow(&last, share);
        assert_eq!(bits(&average), bits(&once));

        let with = Course {
            rounds: 1,
            ..WRITER
        };
        let without = Course {
            average: None,
            ..with
        };
        let kept = |course| bits(&learned(course, WRITER_ALONE, &lines).weights);
        assert_eq!(kept(&without), bits(&last));
        assert_eq!(kept(&with), bits(&average));
    }

    #[test]
    fn the_reader_keeps_its_last_weights() {
        let lines = wavy(20);
        let [last, _] = by_hand(Network::Reader, &lines, 1.0);
        let once = Course {
            rounds: 1,
            ..READER
        };
        let kept = learned(&once, Network::Reader, &lines);
        assert_eq!(bits(&kept.weights), bits(&last));
    }

    #[test]
    fn a_few_lines_are_enough_to_leave_the_start() {
        // Two steps in each round.
        let kept = learned(&WRITER, WRITER_ALONE, &wavy(20));
        let kept = kept.check_gain().unwrap();
        assert_ne!(bits(&kept.weights), bits(&Weights::of(&tiny(), "writer")));
    }

    #[test]
    fn the_window_is_six_rounds_of_any_length() {
        for steps in [1, 2, 113] {
            assert_eq!(WRITER.share(steps), 1.0 / (6 * steps) as f32);
            assert_eq!(READER.share(steps), 1.0);
        }
        assert_eq!(WRITER.share(0), 1.0);
    }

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
        judged(&WRITER, losses, |_| None)
    }

    fn judged(
        course: &Course,
        losses: &[Loss],
        readable: impl Fn(usize) -> Option<Readable>,
    ) -> Kept<usize> {
        let next = |round: usize| {
            let round = round + 1;
            let found = Judged {
                loss: losses[round],
                readable: readable(round),
            };
            Ok((round, found))
        };
        keep_best(course, 0, losses[0], next).unwrap()
    }

    /// The same with how many of 160 words can be read after each round. The
    /// loss at the start is 9. Gives the number of rounds and the one kept.
    fn with_words(rounds: &[(f64, usize)]) -> (usize, usize) {
        let losses = rounds.iter().map(|r| plain(r.0));
        let losses: Vec<Loss> = [plain(9.0)].into_iter().chain(losses).collect();
        let readable = |round: usize| {
            Some(Readable {
                passed: rounds[round - 1].1,
                tries: 160,
            })
        };
        let kept = judged(&WRITER, &losses, readable);
        assert_eq!(kept.after, losses[kept.weights]);
        (kept.rounds, kept.weights)
    }

    #[test]
    fn a_better_round_wins_only_while_half_can_be_read() {
        // Exactly half is enough.
        let rounds = [(5.0, 100), (4.0, 80), (3.0, 79), (4.5, 90), (4.5, 90)];
        assert_eq!(with_words(&rounds), (5, 2));
    }

    #[test]
    fn one_round_with_few_words_does_not_end_it() {
        let rounds = [
            (7.0, 90),
            (6.0, 60),
            (5.0, 90),
            (4.0, 60),
            (3.0, 90),
            (2.0, 60),
            (1.0, 60),
            (0.0, 160),
        ];
        assert_eq!(with_words(&rounds), (7, 5));
    }

    #[test]
    fn two_rounds_in_a_row_with_few_words_end_it() {
        let rounds = [(7.0, 90), (6.0, 79), (5.0, 0), (4.0, 160)];
        assert_eq!(with_words(&rounds), (3, 1));
    }

    #[test]
    fn rounds_with_few_words_before_the_first_with_half_do_not_end_it() {
        // The first one with half wins with a higher loss, too.
        let rounds = [
            (5.0, 0),
            (4.0, 10),
            (3.0, 20),
            (3.5, 80),
            (2.0, 70),
            (3.4, 85),
            (2.0, 70),
            (2.0, 70),
        ];
        assert_eq!(with_words(&rounds), (8, 6));
    }

    #[test]
    fn without_a_round_with_half_the_lowest_loss_wins() {
        let rounds = [
            (5.0, 79),
            (4.0, 0),
            (3.0, 10),
            (4.0, 70),
            (4.0, 70),
            (4.0, 70),
        ];
        assert_eq!(with_words(&rounds), (6, 3));
    }

    #[test]
    fn words_that_can_be_read_are_no_gain_without_a_lower_loss() {
        let losses = [9.0, 8.0, 9.5, 9.6, 9.7, 9.8].map(plain);
        let readable = |round: usize| {
            Some(Readable {
                passed: if round == 1 { 10 } else { 160 },
                tries: 160,
            })
        };
        let kept = judged(&WRITER, &losses, readable);
        assert_eq!((kept.rounds, kept.weights), (5, 2));
        assert!(kept.check_gain().is_err_and(|e| e == TrainError::NoGain));
    }

    #[test]
    fn a_round_without_a_loss_never_wins_with_its_words() {
        let bad = f64::NAN;
        let rounds = [(bad, 160), (5.0, 10), (bad, 160), (bad, 160), (bad, 160)];
        assert_eq!(with_words(&rounds), (5, 2));
    }

    #[test]
    fn the_words_are_written_with_the_average_and_not_with_the_last_weights() {
        let lines = wavy(20);
        let [last, average] = by_hand(WRITER_ALONE, &lines, 1.0 / 12.0);
        let control = Control::new();
        let run = Run::new(&LearnOptions::default().threads(2), &control, 50);
        let count = |w: &Weights, limit| {
            let stage = Control::new();
            let m = tiny_with(" mix.", limit);
            let found = WRITER_ALONE.readable(w, &m, 2, &stage.whole(MOST_WORDS));
            found.unwrap().unwrap().passed
        };
        // The two limits around the best word of the average. The best one of
        // the last weights is not between them, so one limit tells them apart.
        let (mut below, mut above) = (0.0_f32, 1e6_f32);
        while below.next_up() < above {
            let middle = below.midpoint(above);
            if count(&average, middle) == 0 {
                below = middle;
            } else {
                above = middle;
            }
        }
        let differ = |limit: &f32| count(&average, *limit) != count(&last, *limit);
        let limit = [below, above].into_iter().find(differ).unwrap();

        let once = Course {
            rounds: 1,
            ..WRITER
        };
        let m = tiny_with(" mix.", limit);
        let kept = go_through(&once, WRITER_ALONE, &m, &lines, &run).unwrap();
        assert_eq!(kept.rounds, 1);
        let found = kept.readable.map(|found| found.passed);
        assert_eq!(found, Some(count(&average, limit)));
    }

    /// The tiny model can write one of the words, "mix", once in each round
    /// of words.
    #[test]
    fn only_the_writer_is_judged_by_words() {
        let control = Control::new();
        let run = Run::new(&LearnOptions::default(), &control, 50);
        let count = |network: Network, limit| {
            let m = tiny_with(" mix.", limit);
            let w = Weights::of(&m, network.name());
            let stage = run.stage(Step::Writer, MOST_WORDS);
            let found = network.readable(&w, &m, 2, &stage).unwrap();
            found.map(|found| (found.passed, found.tries))
        };
        assert_eq!(count(WRITER_ALONE, f32::MAX), Some((4, 160)));
        assert_eq!(count(WRITER_ALONE, 0.0), Some((0, 160)));
        assert_eq!(count(Network::Reader, f32::MAX), None);

        // It is about these weights and not those of the model.
        let m = tiny_with(" mix.", f32::MAX);
        let mut w = Weights::of(&m, "writer");
        w.get_mut("writer.output_layer.bias").data[0] = f32::NAN;
        let stage = run.stage(Step::Writer, MOST_WORDS);
        assert_eq!(WRITER_ALONE.readable(&w, &m, 2, &stage).unwrap(), None);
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
        let losses: Vec<Loss> = (0..40).map(|i| plain(f64::from(i))).collect();
        assert_eq!(judged(&READER, &losses, |_| None).rounds, 6);
    }

    #[test]
    fn no_better_round_is_no_gain() {
        let kept = |weights, after| Kept {
            weights,
            before: plain(2.0),
            after: plain(after),
            readable: None,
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
