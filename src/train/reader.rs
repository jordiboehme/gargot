//! The learning step of the network that reads: the CTC loss of lines and its
//! gradient. Also how well it reads what the writer would do, which is the
//! reward of the writer.

use std::sync::atomic::AtomicBool;

use super::cell::{Cell, Layer, Trace, log_sum};
use super::sample::Line;
use super::weights::{Weights, share_lines};
use crate::reader::{deviations, divided, lattice, log_add, log_softmax, sources, without_size};

/// How well the network reads lines.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Loss {
    /// The CTC loss for each letter of a text, as a mean over all lines. A
    /// line whose loss is not finite, because it cannot hold its text or the
    /// weights are broken, is in the mean as 0. Infinite when no line counts.
    pub mean: f64,
    /// How many lines have a finite loss. Only when these are all can `mean`
    /// be compared with another one.
    pub lines: usize,
}

impl Loss {
    /// From the share of each line in the mean, `None` when its loss is not
    /// finite.
    pub(crate) fn of(lines: impl IntoIterator<Item = Option<f64>>) -> Loss {
        let counted: Vec<f64> = lines.into_iter().flatten().collect();
        Loss {
            mean: if counted.is_empty() {
                f64::INFINITY
            } else {
                counted.iter().sum()
            },
            lines: counted.len(),
        }
    }
}

/// How much the loss of a line counts in the mean over so many `lines`, for
/// each letter.
pub(crate) fn share_of(line: &Line, lines: usize) -> f64 {
    1.0 / (lines * line.text.len().max(1)) as f64
}

/// The loss of `lines` without a gradient. `None` when `stop` was set
/// meanwhile.
pub(crate) fn loss(
    w: &Weights,
    lines: &[&Line],
    threads: usize,
    stop: &AtomicBool,
) -> Option<Loss> {
    go(w, lines, threads, stop, None)
}

/// The loss of `lines`. Adds the gradient of its mean to `g`. `None` when
/// `stop` was set meanwhile.
pub(crate) fn learn_step(
    w: &Weights,
    lines: &[&Line],
    threads: usize,
    stop: &AtomicBool,
    g: &mut Weights,
) -> Option<Loss> {
    go(w, lines, threads, stop, Some(g))
}

fn go(
    w: &Weights,
    lines: &[&Line],
    threads: usize,
    stop: &AtomicBool,
    g: Option<&mut Weights>,
) -> Option<Loss> {
    let net = Net::new(w);
    let one = |line: &Line, g: Option<&mut Weights>| {
        let share = share_of(line, lines.len());
        let found = net.line(line, share as f32, stop, g)?;
        Some(found.map(|loss| share * loss))
    };
    Some(Loss::of(share_lines(lines, threads, g, &one)?))
}

/// The CTC loss of the text of `line` for other `steps`, as many as it has:
/// what the writer would do there. Not divided by the letters, `Some(None)`
/// when it is not finite. Puts the gradient for the steps times `share` into
/// `d_steps`; the network itself gets none. `None` when `stop` was set
/// meanwhile.
///
/// The network sees the steps divided by the size of the real ones. So the
/// size is a constant, and steps that are all too small stay too small.
pub(crate) fn readable_step(
    net: &Net,
    line: &Line,
    steps: &[[f32; 3]],
    share: f32,
    stop: &AtomicBool,
    d_steps: Option<&mut [[f32; 3]]>,
) -> Option<Option<f64>> {
    let size = deviations(&line.steps);
    let (mut layers, values, log_probs) = net.forward(divided(steps, size), stop)?;
    let Some(found) = ctc(&log_probs, net.classes, &line.text) else {
        return Some(None);
    };
    if let Some(d_steps) = d_steps {
        let d = found.back(&log_probs, share);
        let d = net.back(steps.len(), &mut layers, &values, &d, stop, None)?;
        // The way back through the division.
        d_steps.as_flattened_mut().copy_from_slice(&d);
        for d in d_steps {
            d[0] /= size[0];
            d[1] /= size[1];
        }
    }
    Some(Some(found.loss))
}

/// The reading network, ready to learn.
pub(crate) struct Net {
    /// Of each layer the cell that goes forward, and the one that goes from
    /// the end of a line to its start.
    layers: Vec<[Cell; 2]>,
    last: Layer,
    classes: usize,
}

/// What a layer did with a line. The rows of the second side go from the end
/// of the line to its start.
struct Passed {
    inputs: [Vec<f32>; 2],
    traces: [Trace; 2],
}

/// The rows of `v`, each `wide` long, from the last to the first.
fn backwards(v: &[f32], wide: usize) -> Vec<f32> {
    v.chunks_exact(wide).rev().flatten().copied().collect()
}

impl Net {
    pub(crate) fn new(w: &Weights) -> Net {
        let layers = (0..)
            .take_while(|i| w.0.contains_key(&format!("reader.lstm.weight_ih_l{i}")))
            .map(|i| {
                ["", "_reverse"].map(|side| Cell::new(w, "reader.lstm", &format!("_l{i}{side}")))
            });
        Net {
            layers: layers.collect(),
            last: Layer::new(w, "reader.fc"),
            classes: w.get("reader.fc.weight").rows,
        }
    }

    /// The CTC loss of one line, not divided by its letters, `Some(None)` when
    /// it is not finite. With `g`, adds the gradient times `share`. `None`
    /// when `stop` was set meanwhile; then the gradient is not whole.
    fn line(
        &self,
        line: &Line,
        share: f32,
        stop: &AtomicBool,
        g: Option<&mut Weights>,
    ) -> Option<Option<f64>> {
        let (mut layers, values, log_probs) = self.forward(without_size(&line.steps), stop)?;
        let Some(found) = ctc(&log_probs, self.classes, &line.text) else {
            return Some(None);
        };
        if let Some(g) = g {
            let d = found.back(&log_probs, share);
            self.back(line.steps.len(), &mut layers, &values, &d, stop, Some(g))?;
        }
        Some(Some(found.loss))
    }

    /// What each layer did with the `values`, three for each point, then the
    /// outputs of the last one, and the log probabilities of the classes for
    /// each point.
    fn forward(
        &self,
        mut values: Vec<f32>,
        stop: &AtomicBool,
    ) -> Option<(Vec<Passed>, Vec<f32>, Vec<f32>)> {
        let mut wide = 3;
        let points = values.len() / wide;
        let mut layers = Vec::with_capacity(self.layers.len());
        for cells in &self.layers {
            let turned = backwards(&values, wide);
            let inputs = [values, turned];
            let run = |side: usize| cells[side].run(points, &inputs[side], stop);
            let traces = [run(0)?, run(1)?];
            let n = cells[0].size();
            let turned = backwards(traces[1].outputs(), n);
            let rows = traces[0].outputs().chunks_exact(n);
            values = rows
                .zip(turned.chunks_exact(n))
                .flat_map(|(there, back)| there.iter().chain(back))
                .copied()
                .collect();
            wide = 2 * n;
            layers.push(Passed { inputs, traces });
        }
        let out = self.last.run(points, &values);
        let log_probs = out
            .chunks_exact(self.classes)
            .flat_map(|v| log_softmax(v.to_vec()))
            .collect();
        Some((layers, values, log_probs))
    }

    /// Goes back through all layers. With `g`, adds the gradient. `d` is for
    /// the outputs before the softmax, `values` went into the last layer. The
    /// result is for what went into the first one.
    fn back(
        &self,
        points: usize,
        layers: &mut [Passed],
        values: &[f32],
        d: &[f32],
        stop: &AtomicBool,
        mut g: Option<&mut Weights>,
    ) -> Option<Vec<f32>> {
        if let Some(g) = g.as_deref_mut() {
            self.last.learn(points, d, values, g);
        }
        let mut d_values = vec![0.0; values.len()];
        self.last.back(points, d, &mut d_values);
        for (cells, passed) in self.layers.iter().zip(layers).rev() {
            let n = cells[0].size();
            let mut below = vec![0.0; passed.inputs[0].len()];
            for (side, cell) in cells.iter().enumerate() {
                let rows = d_values.chunks_exact(2 * n);
                let mut dh: Vec<f32> = rows.flat_map(|d| &d[side * n..][..n]).copied().collect();
                if side == 1 {
                    dh = backwards(&dh, n);
                }
                let trace = &mut passed.traces[side];
                cell.back(&dh, trace, stop)?;
                if let Some(g) = g.as_deref_mut() {
                    cell.learn(points, trace, &passed.inputs[side], g);
                }
                let wide = below.len() / points;
                if side == 1 {
                    below = backwards(&below, wide);
                }
                cell.inputs_back(points, trace, &mut below);
                if side == 1 {
                    below = backwards(&below, wide);
                }
            }
            d_values = below;
        }
        Some(d_values)
    }
}

/// What the ink says about a text.
struct Ctc {
    /// The negative log likelihood of the text.
    loss: f64,
    /// For each point, how much of the likelihood goes through each class.
    shares: Vec<f32>,
}

impl Ctc {
    /// The gradient for the outputs before the softmax, times `share`.
    fn back(&self, log_probs: &[f32], share: f32) -> Vec<f32> {
        let pairs = log_probs.iter().zip(&self.shares);
        pairs.map(|(p, own)| share * (p.exp() - own)).collect()
    }
}

/// The CTC loss of `text` for the log probabilities of the `classes` at each
/// point. `None` when it is not finite.
fn ctc(log_probs: &[f32], classes: usize, text: &[usize]) -> Option<Ctc> {
    if log_probs.is_empty() || !log_probs.iter().all(|p| p.is_finite()) {
        return None;
    }
    let mut lattice = lattice(text);
    let (there, sum) = ways(log_probs.chunks_exact(classes), &lattice);
    let places = lattice.len();
    let end = there[there.len() - places..].iter().rev().take(2).copied();
    let loss = -(sum + f64::from(end.fold(f32::NEG_INFINITY, log_add)));
    if !loss.is_finite() {
        return None;
    }
    // From the end it is the same with everything turned around.
    lattice.reverse();
    let (back, _) = ways(log_probs.chunks_exact(classes).rev(), &lattice);
    lattice.reverse();

    let mut shares = vec![0.0; log_probs.len()];
    let back = back.chunks_exact(places).rev();
    let both = there.chunks_exact(places).zip(back);
    let points = log_probs
        .chunks_exact(classes)
        .zip(shares.chunks_exact_mut(classes));
    for ((there, back), (p, shares)) in both.zip(points) {
        // Both ways have the point itself in them, so it goes out once.
        let through: Vec<f32> = there
            .iter()
            .zip(back.iter().rev())
            .zip(&lattice)
            .map(|((there, back), class)| there + back - p[*class])
            .collect();
        // Both ways together can be far from 0, where the logs are coarse.
        let top = through.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let through: Vec<f32> = through.iter().map(|v| (v - top).exp()).collect();
        let total: f32 = through.iter().sum();
        for (one, class) in through.iter().zip(&lattice) {
            shares[*class] += one / total;
        }
    }
    Some(Ctc { loss, shares })
}

/// The log of the likelihood of all ways to each place of the lattice at each
/// point. Each point is without the sum over its places, and the second
/// result is the sum of those: so the numbers stay small and exact, however
/// long the line is.
fn ways<'a>(
    log_probs: impl ExactSizeIterator<Item = &'a [f32]>,
    lattice: &[usize],
) -> (Vec<f32>, f64) {
    let places = lattice.len();
    let mut all: Vec<f32> = Vec::with_capacity(log_probs.len() * places);
    let mut sum = 0.0;
    for (t, p) in log_probs.enumerate() {
        for (i, class) in lattice.iter().enumerate() {
            let before = if t == 0 {
                if i < 2 { 0.0 } else { f32::NEG_INFINITY }
            } else {
                let last = &all[(t - 1) * places..][..places];
                let from = sources(lattice, i).map(|j| last[j]);
                from.fold(f32::NEG_INFINITY, log_add)
            };
            all.push(before + p[*class]);
        }
        let total = log_sum(&all[t * places..]);
        all[t * places..].iter_mut().for_each(|v| *v -= total);
        sum += f64::from(total);
    }
    (all, sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{real_model, tiny};
    use crate::train::testing::{
        largest_error, points_until_finished, shortest_and_longest, slope, slowest_stop, speed,
        tiny_training, wavy_line,
    };
    use crate::writer::{Ink, InkPoint};

    static NEVER: AtomicBool = AtomicBool::new(false);

    fn loss(w: &Weights, lines: &[&Line], threads: usize) -> Loss {
        super::loss(w, lines, threads, &NEVER).unwrap()
    }

    fn learn_step(w: &Weights, lines: &[&Line], threads: usize, g: &mut Weights) -> Loss {
        super::learn_step(w, lines, threads, &NEVER, g).unwrap()
    }

    fn numbers(g: &Weights) -> Vec<f32> {
        g.0.values().flat_map(|t| &t.data).copied().collect()
    }

    #[test]
    fn reader_gradients_match_pytorch() {
        let (w, r) = (Weights::of(&tiny(), "reader"), tiny_training());
        let lines = r.lines();
        let lines: Vec<&Line> = lines.iter().collect();
        for threads in [1, 2, 8] {
            let mut g = w.zeros_like();
            let found = learn_step(&w, &lines, threads, &mut g);
            assert!((found.mean / r.ctc - 1.0).abs() < 1e-5, "{found:?}");
            assert_eq!(found.lines, 3);
            assert_eq!(found, loss(&w, &lines, threads));
            let error = largest_error(&g, &r.gradients);
            println!("largest error {error:e}");
            assert!(error < 1e-4, "{error}");
        }
    }

    /// The gradient of each line is for the mean over one line.
    #[test]
    fn lines_do_not_change_each_other() {
        let (w, r) = (Weights::of(&tiny(), "reader"), tiny_training());
        let lines = r.lines();
        let mut sum = w.zeros_like();
        for line in &lines {
            learn_step(&w, &[line], 1, &mut sum);
        }
        let mut together = w.zeros_like();
        learn_step(&w, &lines.iter().collect::<Vec<_>>(), 2, &mut together);
        for (a, b) in numbers(&together).iter().zip(numbers(&sum)) {
            assert!((a - b / 3.0).abs() < 1e-5, "{a} {b}");
        }
    }

    #[test]
    fn a_line_that_cannot_hold_its_text_adds_nothing() {
        let (w, r) = (Weights::of(&tiny(), "reader"), tiny_training());
        let lines = r.lines();
        let line = |text: &[usize], steps: &[[f32; 3]]| Line {
            text: text.into(),
            steps: steps.into(),
        };
        let short = line(&[1, 2, 3, 4], &lines[0].steps[..3]);
        // Twins need a point between them.
        let twins = line(&[1, 1, 1], &lines[0].steps[..4]);
        let empty = line(&[1, 2], &[]);
        let mut broken = lines[0].clone();
        broken.steps[5][0] = f32::NAN;
        let (mut alone, mut beside) = (w.zeros_like(), w.zeros_like());
        let one = learn_step(&w, &[&lines[0]], 1, &mut alone);
        let all = [&short, &lines[0], &twins, &empty, &broken];
        let five = learn_step(&w, &all, 1, &mut beside);
        assert_eq!((one.lines, five.lines), (1, 1));
        let off = five.mean * 5.0 / one.mean - 1.0;
        assert!(off.abs() < 1e-6, "{five:?} {one:?}");
        for (a, b) in numbers(&alone).iter().zip(numbers(&beside)) {
            assert!((a - b * 5.0).abs() < 1e-5, "{a} {b}");
        }
        let mut nothing = w.zeros_like();
        for lines in [&[&short, &empty][..], &[]] {
            assert_eq!(learn_step(&w, lines, 2, &mut nothing), NOTHING);
            assert_eq!(loss(&w, lines, 2), NOTHING);
        }
        assert!(numbers(&nothing).iter().all(|v| *v == 0.0));
    }

    /// What no line gives.
    const NOTHING: Loss = Loss {
        mean: f64::INFINITY,
        lines: 0,
    };

    #[test]
    fn broken_weights_never_look_good() {
        let mut w = Weights::of(&tiny(), "reader");
        w.get_mut("reader.fc.bias").data[0] = f32::NAN;
        let lines = tiny_training().lines();
        let lines: Vec<&Line> = lines.iter().collect();
        assert_eq!(loss(&w, &lines, 2), NOTHING);
        let mut g = w.zeros_like();
        assert_eq!(learn_step(&w, &lines, 2, &mut g), NOTHING);
        assert!(numbers(&g).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn the_same_threads_give_the_same_gradient() {
        let w = Weights::of(&tiny(), "reader");
        let lines: Vec<Line> = (0..7).map(|i| wavy_line(5, 20 + 9 * i, i as u64)).collect();
        let lines: Vec<&Line> = lines.iter().collect();
        let go = || {
            let mut g = w.zeros_like();
            learn_step(&w, &lines, 3, &mut g);
            numbers(&g)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        };
        let first = go();
        assert!((0..5).all(|_| go() == first));
    }

    #[test]
    fn the_gradient_is_the_slope_of_the_loss() {
        let w = Weights::of(&tiny(), "reader");
        let [short, long] = shortest_and_longest();
        for lines in [&[&short][..], &[&short, &long]] {
            let mut g = w.zeros_like();
            learn_step(&w, lines, 2, &mut g);
            let found = slope(&w, &g, |w| loss(w, lines, 2).mean);
            assert!((found - 1.0).abs() < 1e-2, "{found}");
        }
    }

    /// Learning must see the same as reading does.
    #[test]
    fn the_loss_is_the_score_of_the_reader() {
        let m = tiny();
        let line = wavy_line(5, 70, 3);
        let point = |s: &[f32; 3]| InkPoint {
            dx: s[0],
            dy: s[1],
            lift: s[2] > 0.5,
            letter: 0,
        };
        let points = line.steps.iter().map(point).collect();
        let score = crate::reader::read(&m, &Ink { points }, &line.text).score;
        let found = loss(&Weights::of(&m, "reader"), &[&line], 1).mean;
        assert!((found - f64::from(score)).abs() < 1e-4, "{found} {score}");
    }

    /// Against the same sums in f64, for a line whose points all look the
    /// same: half blank, and a quarter each of two letters.
    #[test]
    fn long_lines_stay_exact() {
        let points = 2600;
        let log_probs = [0.5_f32, 0.25, 0.25].map(f32::ln).repeat(points);
        let text: Vec<usize> = (0..100).map(|i| i % 2).collect();
        let found = ctc(&log_probs, 3, &text).unwrap();

        let p = |place: usize| if place.is_multiple_of(2) { 0.5 } else { 0.25 };
        let (mut ways, mut loss) = (Vec::<Vec<f64>>::new(), 0.0);
        for t in 0..points {
            let before = |i: usize| match t {
                0 => f64::from(u8::from(i < 2)),
                // A letter can also follow the letter before it.
                _ => (0..=i.min(1 + i % 2)).map(|n| ways[t - 1][i - n]).sum(),
            };
            let now: Vec<f64> = (0..201).map(|i| before(i) * p(i)).collect();
            let all: f64 = now.iter().sum();
            ways.push(now.iter().map(|v| v / all).collect());
            loss -= all.ln();
        }
        loss -= (ways[points - 1][199] + ways[points - 1][200]).ln();
        // f32 rounds every point here the same way, about 1e-6 each, so the
        // errors do not cancel. For a letter it is as near as a short line.
        let off = (found.loss - loss) / text.len() as f64;
        assert!(off.abs() < 1e-4, "{} {loss}", found.loss);

        for (t, shares) in found.shares.as_chunks::<3>().0.iter().enumerate() {
            // Line and text are the same from the end.
            let back = &ways[points - 1 - t];
            let through = |i: usize| ways[t][i] * back[200 - i] / p(i);
            let blank: f64 = (0..201).step_by(2).map(through).sum();
            let all: f64 = (0..201).map(through).sum();
            let off = f64::from(shares[0]) - blank / all;
            assert!(off.abs() < 1e-4, "{t}: {off}");
            assert!(
                (shares.iter().sum::<f32>() - 1.0).abs() < 1e-5,
                "{shares:?}"
            );
        }
    }

    /// Not only between two lines: one can be long. Each cell goes there and
    /// back.
    #[test]
    fn a_line_can_be_stopped_at_every_point() {
        let w = Weights::of(&tiny(), "reader");
        let net = Net::new(&w);
        let line = wavy_line(5, 30, 1);
        let points = points_until_finished(|stop| {
            net.line(&line, 1.0, stop, Some(&mut w.zeros_like()))
                .map(drop)
        });
        assert!(points >= 4 * net.layers.len() * 30, "{points}");
    }

    #[test]
    #[ignore = "needs the real model, and measures"]
    fn the_longest_lines_can_be_stopped() {
        let w = Weights::of(&real_model().0, "reader");
        let [_, line] = shortest_and_longest();
        let threads = std::thread::available_parallelism().unwrap().get();
        let (_, slowest) = slowest_stop(&[&line; 16], |lines, stop| {
            super::learn_step(&w, lines, threads, stop, &mut w.zeros_like()).map(drop)
        });
        assert!(slowest.as_secs_f64() < 0.5, "{slowest:?}");
    }

    #[test]
    #[ignore = "needs the real model, and measures"]
    fn speed_of_a_step() {
        let w = Weights::of(&real_model().0, "reader");
        speed(&w, |w, lines, threads, g| {
            learn_step(w, lines, threads, g);
        });
    }
}
