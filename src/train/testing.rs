//! What the tests of the learning steps share: the loss and the gradients
//! PyTorch computes, made-up lines and a measurement.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::Deserialize;

use super::sample::Line;
use super::weights::Weights;
use crate::net::Rng;

/// What `tools/reference.py train` wrote about the tiny model.
#[derive(Deserialize)]
pub(crate) struct Training {
    texts: Vec<Vec<usize>>,
    lines: Vec<Vec<[f32; 3]>>,
    pub lift_weight: f32,
    pub pen: f64,
    pub lift: f64,
    pub ctc: f64,
    pub gradients: BTreeMap<String, Vec<f32>>,
    pub adam: AdamSteps,
    pub reward: Rewarded,
}

/// The same loss of the writer with the reward for readable writing.
#[derive(Deserialize)]
pub(crate) struct Rewarded {
    pub weight: f32,
    /// The mean loss of the reader for the expected steps, without the weight.
    pub ctc: f64,
    /// For each line the gradient of the reward alone, with its weight, for
    /// the outputs of the writer.
    pub outputs: Vec<Vec<f32>>,
    /// The gradients of the whole loss.
    pub gradients: BTreeMap<String, Vec<f32>>,
}

#[derive(Deserialize)]
pub(crate) struct AdamSteps {
    pub rate: f32,
    pub limit: f32,
    pub start: Vec<Vec<f32>>,
    pub steps: Vec<AdamStep>,
}

#[derive(Deserialize)]
pub(crate) struct AdamStep {
    pub gradient: Vec<Vec<f32>>,
    pub after: Vec<Vec<f32>>,
}

impl Training {
    pub(crate) fn lines(&self) -> Vec<Line> {
        let line = |(text, steps): (&Vec<usize>, &Vec<[f32; 3]>)| Line {
            text: text.clone(),
            steps: steps.clone(),
        };
        self.texts.iter().zip(&self.lines).map(line).collect()
    }
}

pub(crate) fn tiny_training() -> Training {
    serde_json::from_str(include_str!("../../tests/fixtures/tiny_train.json")).unwrap()
}

fn length(v: impl Iterator<Item = f32>) -> f64 {
    v.map(|v| f64::from(v).powi(2)).sum::<f64>().sqrt()
}

/// The error of a gradient, as a share of its length.
pub(crate) fn error(found: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(found.len(), expected.len());
    let off = found.iter().zip(expected).map(|(a, b)| a - b);
    length(off) / length(expected.iter().copied())
}

/// The largest error of a tensor in `g`, as a share of its length.
pub(crate) fn largest_error(g: &Weights, expected: &BTreeMap<String, Vec<f32>>) -> f64 {
    let errors = g.0.iter().map(|(name, t)| error(&t.data, &expected[name]));
    let errors: Vec<f64> = errors.collect();
    assert!(!errors.is_empty() && errors.iter().all(|e| e.is_finite()));
    errors.into_iter().fold(0.0, f64::max)
}

/// How the loss changes along the gradient `g` by finite differences, over
/// what the gradient says about it. 1 when the gradient is right.
pub(crate) fn slope(w: &Weights, g: &Weights, loss: impl Fn(&Weights) -> f64) -> f64 {
    let at = |far: f32| {
        let mut w = w.clone();
        for (w, g) in w.0.values_mut().zip(g.0.values()) {
            for (w, g) in w.data.iter_mut().zip(&g.data) {
                *w += far * g;
            }
        }
        loss(&w)
    };
    let length = length(g.0.values().flat_map(|t| &t.data).copied());
    // As a step of this length, whatever the gradient is like.
    let far = 0.01 / length;
    (at(far as f32) - at(-far as f32)) / (2.0 * far * length * length)
}

/// The shortest line there is and the longest: one letter of one point, and
/// 2600 points.
pub(crate) fn shortest_and_longest() -> [Line; 2] {
    let short = Line {
        text: vec![2],
        steps: vec![[0.3, -0.4, 1.0]],
    };
    let mut long = wavy_line(5, 2600, 4);
    long.text.truncate(40);
    [short, long]
}

/// A smooth line of `points` points and one letter for every 10 of them,
/// from the first `letters` of an alphabet.
pub(crate) fn wavy_line(letters: usize, points: usize, seed: u64) -> Line {
    let mut rng = Rng::new(seed);
    let waves: [[f64; 2]; 2] = std::array::from_fn(|_| [rng.uniform(), 6.0 * rng.uniform()]);
    let wave = |t: usize, [fast, from]: [f64; 2]| (t as f64 * (0.2 + 0.5 * fast) + from).sin();
    let step = |t: usize| {
        let lift = t % 23 == 22 || t + 1 == points;
        let [x, y] = waves.map(|w| wave(t, w) as f32);
        [x, y, f32::from(u8::from(lift))]
    };
    Line {
        text: (0..points / 10)
            .map(|_| (rng.uniform() * letters as f64) as usize)
            .collect(),
        steps: (0..points).map(step).collect(),
    }
}

thread_local! {
    /// After so many more points `stop` is set.
    static POINTS_LEFT: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// How many points were begun after a stop, by the place of its flag: tests
/// run side by side, each with a flag of its own.
static LATE_POINTS: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

fn place(stop: &AtomicBool) -> usize {
    std::ptr::from_ref(stop).addr()
}

/// How many points were begun on any thread after `stop` was set, since this
/// was last asked. Ask once before, as another flag can have been in its place.
pub(crate) fn late_points(stop: &AtomicBool) -> usize {
    let mut all = LATE_POINTS.lock().unwrap();
    all.remove(&place(stop)).unwrap_or(0)
}

/// Called for every point a cell takes, there and back.
pub(crate) fn count_point(stop: &AtomicBool) {
    if stop.load(Ordering::Relaxed) {
        *LATE_POINTS.lock().unwrap().entry(place(stop)).or_default() += 1;
    }
    let left = POINTS_LEFT.get();
    if left == 0 {
        stop.store(true, Ordering::Relaxed);
    }
    POINTS_LEFT.set(left.saturating_sub(1));
}

/// Stops `learn` after every number of points, until it finishes, and says
/// how many points that were. `learn` must stay on this thread. Counted and
/// not timed, so a busy computer changes nothing.
pub(crate) fn points_until_finished(learn: impl Fn(&AtomicBool) -> Option<()>) -> usize {
    let finished = |points: &usize| {
        POINTS_LEFT.set(*points);
        let found = learn(&AtomicBool::new(false));
        POINTS_LEFT.set(usize::MAX);
        found.is_some()
    };
    (0..).find(finished).expect("it finishes")
}

/// How long `learn` takes for `lines`, and the longest it still goes on after
/// it was stopped, at any time in between.
pub(crate) fn slowest_stop(
    lines: &[&Line],
    learn: impl Fn(&[&Line], &AtomicBool) -> Option<()> + Sync,
) -> (Duration, Duration) {
    let start = Instant::now();
    learn(lines, &AtomicBool::new(false)).unwrap();
    let whole = start.elapsed();
    let stopped = |tenths: u32| {
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let learning = s.spawn(|| (learn(lines, &stop), Instant::now()));
            std::thread::sleep(whole * tenths / 10);
            stop.store(true, Ordering::Relaxed);
            let stopped = Instant::now();
            let (_, ended) = learning.join().unwrap();
            ended.saturating_duration_since(stopped)
        })
    };
    let slowest = (0..10).map(stopped).max().unwrap();
    println!("{whole:?} for all, ended at most {slowest:?} after the stop");
    (whole, slowest)
}

/// Prints how long `learn` takes for a point of 16 lines of 800 points, the
/// best of several tries, which must all give the same gradient.
/// `GARGOT_THREADS` can name the numbers of threads.
pub(crate) fn speed(w: &Weights, learn: impl Fn(&Weights, &[&Line], usize, &mut Weights)) {
    let lines: Vec<Line> = (0..16).map(|i| wavy_line(80, 800, i)).collect();
    let lines: Vec<&Line> = lines.iter().collect();
    let threads = std::env::var("GARGOT_THREADS").unwrap_or("1,4,10".into());
    for threads in threads.split(',').map(|n| n.parse().unwrap()) {
        let lines = if threads == 1 {
            &lines[..2]
        } else {
            &lines[..]
        };
        let mut first = None;
        let mut time = || {
            let mut g = w.zeros_like();
            let start = Instant::now();
            learn(w, lines, threads, &mut g);
            let seconds = start.elapsed().as_secs_f64();
            let numbers: Vec<f32> = g.0.into_values().flat_map(|t| t.data).collect();
            assert!(numbers.iter().all(|v| v.is_finite()));
            assert!(*first.get_or_insert_with(|| numbers.clone()) == numbers);
            seconds * 1e6 / (lines.len() * 800) as f64
        };
        let best = (0..5).map(|_| time()).fold(f64::INFINITY, f64::min);
        println!("{threads} threads: {best:.1} us per point");
    }
}
