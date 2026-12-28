//! The learning step of the network that writes: how well it predicts each
//! pen step of a line from the steps before, and the gradient for that. The
//! numbers in brackets are the equations in Graves 2013.

use std::sync::atomic::AtomicBool;

use super::cell::{Cell, Layer, Trace, go_on, log_sum};
use super::reader::{self, readable_step, share_of};
use super::sample::Line;
use super::weights::{Weights, share_lines};
use crate::model::Model;
use crate::net::sigmoid;
use crate::writer::{look, side_by_side};

/// Beyond these limits writing cannot tell the outputs apart: `tanh` gives a
/// correlation of exactly 1, and a deviation is less than the numbers of a
/// pen step can show. Learning would get numbers there that are too large.
const LARGEST_CORRELATION: f32 = 10.0;
const SMALLEST_DEVIATION: f32 = -16.0;

/// How well the network predicts lines, as sums over all their points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Loss {
    /// The negative log likelihood of the pen steps.
    pub pen: f64,
    /// The binary cross entropy of the lifts, without its weight.
    pub lift: f64,
    pub points: usize,
    /// How well the reader reads what the network would write, without the
    /// weight of the reward. `None` without a reward.
    pub reading: Option<reader::Loss>,
}

/// The reward for readable writing. At every point the network says what it
/// expects next, and the reader reads all of that as one line. How badly it
/// reads the text counts in the loss of the writer. The reader does not learn.
pub(crate) struct Reward {
    reader: reader::Net,
    /// How much the mean loss of the reader counts.
    pub weight: f32,
}

impl Reward {
    /// The reward the reader of `m` gives. `None` when it counts nothing, so
    /// that nothing is read then.
    pub(crate) fn new(m: &Model, weight: f32) -> Option<Reward> {
        (weight != 0.0).then(|| Reward {
            reader: reader::Net::new(&Weights::of(m, "reader")),
            weight,
        })
    }

    /// The part of one of so many `lines` in the mean loss of the reader,
    /// `Some(None)` when it cannot be read. `out` is what the network gave
    /// for the line. Adds the gradient for it to `d`, times the weight.
    /// `None` when `stop` was set meanwhile.
    fn line(
        &self,
        line: &Line,
        lines: usize,
        out: &[f32],
        stop: &AtomicBool,
        d: Option<&mut [f32]>,
    ) -> Option<Option<f64>> {
        let size = out.len() / line.steps.len().max(1);
        let outs = || out.chunks_exact(size.max(1));
        let steps: Vec<[f32; 3]> = outs().map(expected).collect();
        let share = share_of(line, lines);
        let mut d_steps = vec![[0.0; 3]; if d.is_some() { steps.len() } else { 0 }];
        let back = d.is_some().then_some(&mut d_steps[..]);
        let by = self.weight * share as f32;
        let found = readable_step(&self.reader, line, &steps, by, stop, back)?;
        if let Some(d) = d.filter(|_| found.is_some()) {
            let rows = outs().zip(d.chunks_exact_mut(size));
            for ((out, d), (step, d_step)) in rows.zip(steps.iter().zip(&d_steps)) {
                expected_back(out, *step, *d_step, d);
            }
        }
        Some(found.map(|loss| share * loss))
    }
}

/// The step the outputs `out` of a point expect: the mean of the mixtures by
/// their weights, and the probability of the lift.
fn expected(out: &[f32]) -> [f32; 3] {
    let m = out.len() / 6;
    let weights = softmax(&out[1..][..m]);
    let mean = |kind: usize| -> f32 {
        let means = &out[1 + kind * m..][..m];
        weights.iter().zip(means).map(|(w, mean)| w * mean).sum()
    };
    [mean(1), mean(2), sigmoid(out[0])]
}

/// The way back of [`expected`], which gave `step`. Adds to `d` what the
/// outputs did to the loss, `d_step` is for the step.
fn expected_back(out: &[f32], step: [f32; 3], d_step: [f32; 3], d: &mut [f32]) {
    let m = out.len() / 6;
    d[0] += d_step[2] * step[2] * (1.0 - step[2]);
    for (i, weight) in softmax(&out[1..][..m]).into_iter().enumerate() {
        for k in 0..2 {
            let mean = 1 + (1 + k) * m + i;
            d[mean] += d_step[k] * weight;
            d[1 + i] += d_step[k] * weight * (out[mean] - step[k]);
        }
    }
}

fn softmax(v: &[f32]) -> Vec<f32> {
    let all = log_sum(v);
    v.iter().map(|v| (v - all).exp()).collect()
}

/// The loss of `lines` without a gradient. `None` when `stop` was set
/// meanwhile.
pub(crate) fn loss(
    w: &Weights,
    lines: &[&Line],
    reward: Option<&Reward>,
    threads: usize,
    stop: &AtomicBool,
) -> Option<Loss> {
    go(w, lines, 0.0, reward, threads, stop, None)
}

/// The loss of `lines`. Adds to `g` the gradient of
/// `(pen + lift_weight * lift) / points`, and of the `reward`: its weight times
/// the mean loss of the reader. `None` when `stop` was set meanwhile.
pub(crate) fn learn_step(
    w: &Weights,
    lines: &[&Line],
    lift_weight: f32,
    reward: Option<&Reward>,
    threads: usize,
    stop: &AtomicBool,
    g: &mut Weights,
) -> Option<Loss> {
    go(w, lines, lift_weight, reward, threads, stop, Some(g))
}

fn go(
    w: &Weights,
    lines: &[&Line],
    lift_weight: f32,
    reward: Option<&Reward>,
    threads: usize,
    stop: &AtomicBool,
    g: Option<&mut Weights>,
) -> Option<Loss> {
    let net = Net::new(w);
    let points: usize = lines.iter().map(|line| line.steps.len()).sum();
    // What a point counts in the gradient: its pen step and its lift.
    let share = 1.0 / points.max(1) as f32;
    let shares = [share, share * lift_weight];
    let reward = reward.map(|reward| (reward, lines.len()));
    let one = |line: &Line, g: Option<&mut Weights>| net.line(line, shares, reward, stop, g);
    let all = share_lines(lines, threads, g, &one)?;
    Some(Loss {
        pen: all.iter().map(|l| l.pen).sum(),
        lift: all.iter().map(|l| l.lift).sum(),
        points,
        reading: reward.map(|_| reader::Loss::of(all.iter().map(|l| l.reading))),
    })
}

/// The writing network, ready to learn.
struct Net {
    first: Cell,
    second: Cell,
    window: Layer,
    output: Layer,
    letters: usize,
    attention: usize,
}

/// What the network did with a line, a row for each point.
struct Passed {
    /// The inputs of both cells: the pen step before, the letters looked at
    /// and, for the second one, the output of the first.
    first_input: Vec<f32>,
    second_input: Vec<f32>,
    first: Trace,
    second: Trace,
    /// The outputs of both cells side by side.
    both: Vec<f32>,
    /// The parameters of the window, and where its parts stand.
    window: Vec<f32>,
    kappa: Vec<f32>,
    out: Vec<f32>,
}

/// The loss of one line: the sums over its points, and its part in the mean
/// loss of the reader.
#[derive(Default)]
struct LineLoss {
    pen: f64,
    lift: f64,
    reading: Option<f64>,
}

impl Net {
    fn new(w: &Weights) -> Net {
        Net {
            first: Cell::new(w, "writer.lstm1", ""),
            second: Cell::new(w, "writer.lstm2", ""),
            window: Layer::new(w, "writer.window_layer"),
            output: Layer::new(w, "writer.output_layer"),
            letters: w.get("writer.lstm1.weight_ih").cols - 3,
            attention: w.get("writer.window_layer.weight").rows / 3,
        }
    }

    /// The loss of one line. With `g`, adds the gradient, in which the pen
    /// steps and the lifts count as much as `shares` says. The `reward` is for
    /// a mean over so many lines. `None` when `stop` was set meanwhile; then
    /// the gradient is not whole.
    fn line(
        &self,
        line: &Line,
        shares: [f32; 2],
        reward: Option<(&Reward, usize)>,
        stop: &AtomicBool,
        g: Option<&mut Weights>,
    ) -> Option<LineLoss> {
        let mut passed = self.forward(line, stop)?;
        let size = passed.out.len() / line.steps.len().max(1);
        let mut d = vec![0.0; if g.is_some() { passed.out.len() } else { 0 }];
        let mut ds = d.chunks_exact_mut(size.max(1));
        let mut sum = LineLoss::default();
        for (out, step) in passed.out.chunks_exact(size.max(1)).zip(&line.steps) {
            let found = point_loss(out, *step, ds.next().map(|d| (d, shares)));
            sum.pen += f64::from(found[0]);
            sum.lift += f64::from(found[1]);
        }
        if let Some((reward, lines)) = reward {
            let d = g.is_some().then_some(&mut d[..]);
            sum.reading = reward.line(line, lines, &passed.out, stop, d)?;
        }
        if let Some(g) = g {
            self.back(line, &mut passed, &d, stop, g)?;
        }
        Some(sum)
    }

    /// Goes through the line. Each point gets the step before it, the first
    /// one zeros, as in writing.
    fn forward(&self, line: &Line, stop: &AtomicBool) -> Option<Passed> {
        let points = line.steps.len();
        let mut first = self.first.start(points);
        let mut first_input = Vec::with_capacity(points * (3 + self.letters));
        let mut windows = Vec::with_capacity(points * self.letters);
        let mut all_p = Vec::with_capacity(points * 3 * self.attention);
        let mut all_kappa = Vec::with_capacity(points * self.attention);
        let mut window = vec![0.0; self.letters];
        let mut kappa = vec![0.0; self.attention];
        let before: Vec<[f32; 3]> = std::iter::once([0.0; 3])
            .chain(line.steps.iter().copied())
            .take(points)
            .collect();
        for (t, x) in before.iter().enumerate() {
            go_on(stop)?;
            let from = first_input.len();
            first_input.extend(x.iter().chain(&window));
            self.first.step(t, &first_input[from..], &mut first);
            let p = self.window.run(1, first.output(t));
            look(&line.text, &p, &mut kappa, &mut window);
            windows.extend_from_slice(&window);
            all_p.extend(p);
            all_kappa.extend_from_slice(&kappa);
        }
        // From here on every input is known, so all points go at once.
        let rows = points.max(1);
        let second_input = side_by_side(rows, &[before.as_flattened(), &windows, first.outputs()]);
        let second = self.second.run(points, &second_input, stop)?;
        let both = side_by_side(rows, &[first.outputs(), second.outputs()]);
        Some(Passed {
            out: self.output.run(points, &both),
            first_input,
            second_input,
            first,
            second,
            both,
            window: all_p,
            kappa: all_kappa,
        })
    }

    /// Goes back through the line and adds the gradient. `d` is for the
    /// outputs.
    fn back(
        &self,
        line: &Line,
        passed: &mut Passed,
        d: &[f32],
        stop: &AtomicBool,
        g: &mut Weights,
    ) -> Option<()> {
        let points = line.steps.len();
        self.output.learn(points, d, &passed.both, g);
        let mut d_both = vec![0.0; passed.both.len()];
        self.output.back(points, d, &mut d_both);
        let n = self.first.size();
        let half = |second: usize| -> Vec<f32> {
            let rows = d_both.chunks_exact(2 * n);
            rows.flat_map(|d| &d[second * n..][..n]).copied().collect()
        };
        let (mut d_first, d_second) = (half(0), half(1));

        let Passed { second, .. } = passed;
        self.second.back(&d_second, second, stop)?;
        self.second.learn(points, second, &passed.second_input, g);
        let mut d_input = vec![0.0; passed.second_input.len()];
        self.second.inputs_back(points, second, &mut d_input);

        let wide = 3 + self.letters + n;
        let mut d_window = vec![0.0; passed.window.len()];
        let mut carry = self.first.carry();
        let mut d_kappa = vec![0.0; self.attention];
        // For the input of the first cell at the point after.
        let mut d_after = vec![0.0; 3 + self.letters];
        for t in (0..points).rev() {
            go_on(stop)?;
            let d_first = &mut d_first[t * n..][..n];
            let (d_seen, d_h) = d_input[t * wide..][..wide].split_at_mut(3 + self.letters);
            add(d_first, d_h);
            add(d_seen, &d_after);
            let d_window = &mut d_window[t * 3 * self.attention..][..3 * self.attention];
            look_back(
                &line.text,
                &passed.window[t * 3 * self.attention..][..3 * self.attention],
                &passed.kappa[t * self.attention..][..self.attention],
                &d_seen[3..],
                &mut d_kappa,
                d_window,
            );
            self.window.back(1, d_window, d_first);
            self.first
                .step_back(t, d_first, &mut passed.first, &mut carry);
            d_after.fill(0.0);
            self.first.input_back(t, &passed.first, &mut d_after);
        }
        self.window
            .learn(points, &d_window, passed.first.outputs(), g);
        self.first
            .learn(points, &passed.first, &passed.first_input, g);
        Some(())
    }
}

fn add(to: &mut [f32], from: &[f32]) {
    for (to, from) in to.iter_mut().zip(from) {
        *to += from;
    }
}

/// The way back of [`look`] at one point (46 to 51). `d_letters` is for the
/// mix of letters. `d_kappa` comes from the point after and leaves for the
/// one before, as kappa adds up. `d` gets what the parameters `p` did.
fn look_back(
    text: &[usize],
    p: &[f32],
    kappa: &[f32],
    d_letters: &[f32],
    d_kappa: &mut [f32],
    d: &mut [f32],
) {
    let n = kappa.len();
    for i in 0..n {
        let (height, sharpness) = (p[i].exp(), p[n + i].exp());
        for (u, letter) in text.iter().enumerate() {
            let away = kappa[i] - (u + 1) as f32;
            let seen = height * (-sharpness * away * away).exp();
            // Not seen at all: the sharpness can be infinite here.
            if seen == 0.0 {
                continue;
            }
            let part = d_letters[*letter] * seen;
            d[i] += part;
            d[n + i] -= part * sharpness * away * away;
            d_kappa[i] -= part * 2.0 * sharpness * away;
        }
        d[2 * n + i] = d_kappa[i] * p[2 * n + i].exp();
    }
}

/// The loss of one point: of the pen step (26) and of the lift. `out` is what
/// the network gave, `step` what the person did. With `back`, also puts there
/// how `out` changes the loss, with the shares of step and lift.
///
/// The outputs are the lift, then for all mixtures the weight, the means x
/// and y, the logs of the deviations x and y, and the correlation before
/// tanh. With `r` for the last, `1 - tanh(r)^2 = 1 / cosh(r)^2`. So the
/// exponent (24, 25) is a sum of two squares, and nothing is divided by a
/// number near zero:
/// `z / (1 - rho^2) = (x * cosh(r) - y * sinh(r))^2 + y^2`.
///
/// Correlations and deviations beyond the limits count as the limit. Their
/// gradient still goes to the output itself, so learning can bring it back.
fn point_loss(out: &[f32], step: [f32; 3], back: Option<(&mut [f32], [f32; 2])>) -> [f32; 2] {
    let m = out.len() / 6;
    let of = |kind: usize| &out[1 + kind * m..][..m];
    // The logs of the deviations, and the step from the mean in deviations.
    let deviations = |i: usize| [3, 4].map(|kind| of(kind)[i].max(SMALLEST_DEVIATION));
    let away = |i: usize| {
        let [dx, dy] = deviations(i);
        let x = (step[0] - of(1)[i]) * (-dx).exp();
        let y = (step[1] - of(2)[i]) * (-dy).exp();
        let r = of(5)[i].clamp(-LARGEST_CORRELATION, LARGEST_CORRELATION);
        (x, y, r)
    };
    // The log of each mixture's weight times its density.
    let part = |i: usize| {
        let ((x, y, r), [dx, dy]) = (away(i), deviations(i));
        let square = (x * r.cosh() - y * r.sinh()).powi(2) + y * y;
        of(0)[i] - std::f32::consts::TAU.ln() - dx - dy + r.cosh().ln() - 0.5 * square
    };
    let parts: Vec<f32> = (0..m).map(part).collect();
    let (all, weights) = (log_sum(&parts), log_sum(of(0)));
    // `ln(1 + exp(v)) - v * lift`, without a large exp.
    let v = out[0];
    let lift = v.max(0.0) - v * step[2] + (-v.abs()).exp().ln_1p();

    if let Some((d, [pen_share, lift_share])) = back {
        d[0] = lift_share * (sigmoid(v) - step[2]);
        for i in 0..m {
            let (x, y, r) = away(i);
            // How much of the likelihood is from this mixture.
            let own = pen_share * (parts[i] - all).exp();
            let (cosh, sinh) = (r.cosh(), r.sinh());
            let (a, b) = (x * cosh - y * sinh, y * cosh - x * sinh);
            let mut put = |kind: usize, v: f32| d[1 + kind * m + i] = v;
            put(0, pen_share * (of(0)[i] - weights).exp() - own);
            // Without a share the others are 0, also when a number below is
            // too large.
            if own == 0.0 {
                (1..6).for_each(|kind| put(kind, 0.0));
                continue;
            }
            let [dx, dy] = deviations(i);
            put(1, -own * a * cosh * (-dx).exp());
            put(2, -own * b * cosh * (-dy).exp());
            put(3, own * (1.0 - x * a * cosh));
            put(4, own * (1.0 - y * b * cosh));
            put(5, -own * (r.tanh() + a * b));
        }
    }
    [weights - all, lift]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{real_model, tiny};
    use crate::train::testing::{
        error, largest_error, points_until_finished, shortest_and_longest, slope, slowest_stop,
        speed, tiny_training, wavy_line,
    };

    static NEVER: AtomicBool = AtomicBool::new(false);

    fn loss(w: &Weights, lines: &[&Line], threads: usize) -> Loss {
        super::loss(w, lines, None, threads, &NEVER).unwrap()
    }

    fn learn_step(
        w: &Weights,
        lines: &[&Line],
        lift_weight: f32,
        threads: usize,
        g: &mut Weights,
    ) -> Loss {
        super::learn_step(w, lines, lift_weight, None, threads, &NEVER, g).unwrap()
    }

    fn rewarded_step(
        w: &Weights,
        lines: &[&Line],
        lift_weight: f32,
        reward: &Reward,
        threads: usize,
        g: &mut Weights,
    ) -> Loss {
        super::learn_step(w, lines, lift_weight, Some(reward), threads, &NEVER, g).unwrap()
    }

    #[test]
    fn writer_gradients_match_pytorch() {
        let (w, r) = (Weights::of(&tiny(), "writer"), tiny_training());
        let lines = r.lines();
        let lines: Vec<&Line> = lines.iter().collect();
        for threads in [1, 2, 8] {
            let mut g = w.zeros_like();
            let found = learn_step(&w, &lines, r.lift_weight, threads, &mut g);
            assert_eq!(found.points, 92);
            assert!((found.pen / r.pen - 1.0).abs() < 1e-5, "{found:?}");
            assert!((found.lift / r.lift - 1.0).abs() < 1e-5, "{found:?}");
            assert_eq!(found, loss(&w, &lines, threads));
            let error = largest_error(&g, &r.gradients);
            println!("largest error {error:e}");
            assert!(error < 1e-4, "{error}");
        }
    }

    /// The reward alone, for the outputs of the writer.
    #[test]
    fn reward_gradients_match_pytorch() {
        let (m, r) = (tiny(), tiny_training());
        let net = Net::new(&Weights::of(&m, "writer"));
        let reward = Reward::new(&m, r.reward.weight).unwrap();
        let lines = r.lines();
        let mut mean = 0.0;
        for (line, expected) in lines.iter().zip(&r.reward.outputs) {
            let out = net.forward(line, &NEVER).unwrap().out;
            let mut d = vec![0.0; out.len()];
            let go = |d| reward.line(line, lines.len(), &out, &NEVER, d).unwrap();
            let found = go(Some(&mut d));
            assert_eq!(found, go(None));
            mean += found.unwrap();
            let error = error(&d, expected);
            println!("error {error:e}");
            assert!(error < 1e-4, "{error}");
        }
        assert!((mean / r.reward.ctc - 1.0).abs() < 1e-5, "{mean}");
    }

    #[test]
    fn rewarded_gradients_match_pytorch() {
        let (m, r) = (tiny(), tiny_training());
        let w = Weights::of(&m, "writer");
        let reward = Reward::new(&m, r.reward.weight).unwrap();
        let lines = r.lines();
        let lines: Vec<&Line> = lines.iter().collect();
        for threads in [1, 2, 8] {
            let mut g = w.zeros_like();
            let found = rewarded_step(&w, &lines, r.lift_weight, &reward, threads, &mut g);
            let reading = found.reading.unwrap();
            assert_eq!(reading.lines, 3);
            assert!((reading.mean / r.reward.ctc - 1.0).abs() < 1e-5);
            let without = Loss {
                reading: None,
                ..found
            };
            assert_eq!(without, loss(&w, &lines, threads));
            let again = super::loss(&w, &lines, Some(&reward), threads, &NEVER);
            assert_eq!(Some(found), again);
            let error = largest_error(&g, &r.reward.gradients);
            println!("largest error {error:e}");
            assert!(error < 1e-4, "{error}");
        }
    }

    /// Lines of very different length in one batch.
    #[test]
    fn the_rewarded_gradient_is_the_slope_of_the_loss() {
        let m = tiny();
        let w = Weights::of(&m, "writer");
        let reward = Reward::new(&m, 3.0).unwrap();
        let [short, _] = shortest_and_longest();
        let lines = [short, wavy_line(5, 40, 1), wavy_line(5, 300, 2)];
        let lines: Vec<&Line> = lines.iter().collect();
        let mut g = w.zeros_like();
        rewarded_step(&w, &lines, 1.0, &reward, 2, &mut g);
        let found = slope(&w, &g, |w| {
            let found = super::loss(w, &lines, Some(&reward), 2, &NEVER).unwrap();
            let reading = found.reading.unwrap();
            assert_eq!(reading.lines, 3);
            (found.pen + found.lift) / found.points as f64 + 3.0 * reading.mean
        });
        assert!((found - 1.0).abs() < 1e-2, "{found}");
    }

    #[test]
    fn a_line_that_cannot_be_read_still_teaches_the_pen() {
        let m = tiny();
        let w = Weights::of(&m, "writer");
        let reward = Reward::new(&m, 3.0).unwrap();
        // Too few points for its letters.
        let mut line = wavy_line(5, 3, 1);
        line.text = vec![1, 2, 3, 4];
        let (mut with, mut without) = (w.zeros_like(), w.zeros_like());
        let found = rewarded_step(&w, &[&line], 1.0, &reward, 1, &mut with);
        let plain = learn_step(&w, &[&line], 1.0, 1, &mut without);
        assert_eq!(found.reading.unwrap().lines, 0);
        assert_eq!((found.pen, found.lift), (plain.pen, plain.lift));
        let numbers = |g: Weights| g.0.into_values().flat_map(|t| t.data).collect::<Vec<_>>();
        let (with, without) = (numbers(with), numbers(without));
        assert!(with.iter().any(|v| *v != 0.0));
        assert_eq!(with, without);
    }

    /// The unreadable line counts in the mean as 0, so the other one counts
    /// half.
    #[test]
    fn a_line_that_cannot_be_read_halves_the_reward_of_the_other() {
        let m = tiny();
        let w = Weights::of(&m, "writer");
        let reward = Reward::new(&m, 3.0).unwrap();
        let good = wavy_line(5, 40, 1);
        let mut bad = wavy_line(5, 3, 2);
        bad.text = vec![1, 2, 3, 4];
        // What the reward adds to the gradient of the pen.
        let added = |lines: &[&Line]| {
            let (mut with, mut without) = (w.zeros_like(), w.zeros_like());
            let found = rewarded_step(&w, lines, 1.0, &reward, 1, &mut with);
            learn_step(&w, lines, 1.0, 1, &mut without);
            let numbers = |g: Weights| g.0.into_values().flat_map(|t| t.data);
            let added = numbers(with).zip(numbers(without)).map(|(a, b)| a - b);
            (found.reading.unwrap(), added.collect::<Vec<f32>>())
        };
        let (alone, d_alone) = added(&[&good]);
        let (mixed, d_mixed) = added(&[&good, &bad]);
        assert_eq!((alone.lines, mixed.lines), (1, 1));
        assert_eq!(mixed.mean, alone.mean / 2.0);
        let half: Vec<f32> = d_alone.iter().map(|v| v / 2.0).collect();
        let error = error(&d_mixed, &half);
        assert!(error < 1e-4, "{error}");
    }

    /// The gradient of each line is for the mean over its own points.
    #[test]
    fn lines_do_not_change_each_other() {
        let (w, r) = (Weights::of(&tiny(), "writer"), tiny_training());
        let lines = r.lines();
        let mut sum = w.zeros_like();
        for line in &lines {
            let mut g = w.zeros_like();
            let points = learn_step(&w, &[line], 0.5, 1, &mut g).points;
            for t in g.0.values_mut() {
                t.data.iter_mut().for_each(|v| *v *= points as f32 / 92.0);
            }
            sum.add(&g);
        }
        let mut together = w.zeros_like();
        learn_step(&w, &lines.iter().collect::<Vec<_>>(), 0.5, 2, &mut together);
        for (name, t) in &together.0 {
            for (a, b) in t.data.iter().zip(&sum.get(name).data) {
                assert!((a - b).abs() < 1e-5, "{name}: {a} {b}");
            }
        }
    }

    #[test]
    fn the_same_threads_give_the_same_gradient() {
        let w = Weights::of(&tiny(), "writer");
        let lines: Vec<Line> = (0..7).map(|i| wavy_line(5, 20 + 9 * i, i as u64)).collect();
        let lines: Vec<&Line> = lines.iter().collect();
        let go = || {
            let mut g = w.zeros_like();
            learn_step(&w, &lines, 1.0, 3, &mut g);
            let all = g.0.into_values().flat_map(|t| t.data);
            all.map(f32::to_bits).collect::<Vec<_>>()
        };
        let first = go();
        assert!((0..5).all(|_| go() == first));
    }

    #[test]
    fn the_gradient_is_the_slope_of_the_loss() {
        let w = Weights::of(&tiny(), "writer");
        let [short, long] = shortest_and_longest();
        for lines in [&[&short][..], &[&short, &long]] {
            let mut g = w.zeros_like();
            learn_step(&w, lines, 1.0, 2, &mut g);
            let found = slope(&w, &g, |w| {
                let found = loss(w, lines, 2);
                (found.pen + found.lift) / found.points as f64
            });
            assert!((found - 1.0).abs() < 1e-2, "{found}");
        }
    }

    /// The loss and the gradient of a step for mixtures of the same weight,
    /// each with means, logs of the deviations and correlation.
    fn of_mixtures(mixtures: &[[f32; 5]]) -> (f32, Vec<f32>) {
        let mut out = vec![0.0; 1 + mixtures.len()];
        out.extend((0..5).flat_map(|kind| mixtures.iter().map(move |m| m[kind])));
        let mut d = vec![0.0; out.len()];
        let [pen, _] = point_loss(&out, [0.5, -0.8, 0.0], Some((&mut d, [1.0, 1.0])));
        (pen, d)
    }

    #[test]
    fn a_mixture_without_a_share_changes_nothing() {
        let normal = [0.1, 0.2, 0.0, 0.3, 0.4];
        let (alone, d_alone) = of_mixtures(&[normal]);
        for extreme in [
            [0.0, 0.0, 0.0, 0.0, 60.0],
            [0.0, 0.0, 0.0, 0.0, -100.0],
            [0.0, 0.0, -50.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -100.0, 0.0],
            [0.0, 0.0, -200.0, -200.0, 200.0],
            [1e25, 0.0, 0.0, 0.0, 0.0],
        ] {
            let (pen, d) = of_mixtures(&[normal, extreme]);
            let expected = alone + std::f32::consts::LN_2;
            assert!((pen - expected).abs() < 1e-5, "{extreme:?}: {pen}");
            // Both weights, then normal and extreme one after the other.
            assert!((d[1] + 0.5).abs() < 1e-5 && (d[2] - 0.5).abs() < 1e-5);
            for kind in 1..6 {
                let (found, none) = (d[1 + 2 * kind], d[2 + 2 * kind]);
                assert!(
                    (found - d_alone[1 + kind]).abs() < 1e-5,
                    "{extreme:?}: {d:?}"
                );
                assert_eq!(none, 0.0, "{extreme:?}: {d:?}");
            }
        }
    }

    /// Writing gives the same correlation from the limit on.
    #[test]
    fn beyond_the_limit_the_correlation_is_one() {
        assert_eq!(LARGEST_CORRELATION.tanh(), 1.0);
    }

    #[test]
    fn extreme_mixtures_alone_still_give_numbers() {
        for r in [0.0, 60.0, -100.0, 1000.0] {
            for deviation in [0.0, -50.0, -1000.0] {
                let (pen, d) = of_mixtures(&[[0.1, 0.2, deviation, deviation, r]]);
                assert!(pen.is_finite(), "{r} {deviation}: {pen}");
                assert!(d.iter().all(|v| v.is_finite()), "{r} {deviation}: {d:?}");
            }
        }
    }

    #[test]
    fn a_very_sharp_window_gives_numbers() {
        let (mut d_kappa, mut d) = ([0.0], [0.0; 3]);
        look_back(
            &[0, 1],
            &[0.0, 100.0, 0.0],
            &[30.5],
            &[1.0, 1.0],
            &mut d_kappa,
            &mut d,
        );
        assert_eq!((d_kappa, d), ([0.0], [0.0; 3]));
    }

    /// Writing and learning must be the same network.
    #[test]
    fn learning_predicts_what_writing_does() {
        let m = tiny();
        let line = wavy_line(5, 40, 1);
        let net = Net::new(&Weights::of(&m, "writer"));
        let found = net.forward(&line, &NEVER).unwrap().out;
        let writer = crate::writer::Writer::new(&m);
        let mut state = writer.start(1);
        let mut x = [0.0; 3];
        for (t, out) in found.chunks_exact(found.len() / 40).enumerate() {
            let (expected, _) = writer.step(&[&line.text], &[x], &mut state);
            for (a, b) in out.iter().zip(&expected) {
                assert!((a - b).abs() < 1e-5, "{t}: {a} {b}");
            }
            x = line.steps[t];
        }
    }

    #[test]
    fn strange_lines_are_no_panic() {
        let w = Weights::of(&tiny(), "writer");
        let empty = wavy_line(5, 0, 1);
        let mut g = w.zeros_like();
        for lines in [&[][..], &[&empty]] {
            let found = learn_step(&w, lines, 1.0, 4, &mut g);
            assert_eq!((found.pen, found.lift, found.points), (0.0, 0.0, 0));
        }
        let reward = Reward::new(&tiny(), 3.0).unwrap();
        let found = rewarded_step(&w, &[&empty], 1.0, &reward, 4, &mut g);
        assert_eq!((found.points, found.reading.unwrap().lines), (0, 0));
        assert!(g.0.values().flat_map(|t| &t.data).all(|v| *v == 0.0));
    }

    /// Not only between two lines: one can be long. Each cell goes there and
    /// back.
    #[test]
    fn a_line_can_be_stopped_at_every_point() {
        let m = tiny();
        let w = Weights::of(&m, "writer");
        let net = Net::new(&w);
        let line = wavy_line(5, 30, 1);
        let points = |reward: Option<&Reward>| {
            let reward = reward.map(|reward| (reward, 1));
            points_until_finished(|stop| {
                net.line(&line, [1.0; 2], reward, stop, Some(&mut w.zeros_like()))
                    .map(drop)
            })
        };
        let alone = points(None);
        assert!(alone >= 4 * 30, "{alone}");
        // The reader has two cells in each layer.
        let read = points(Reward::new(&m, 3.0).as_ref()) - alone;
        assert!(read >= 4 * m.header().reader_layers * 30, "{read}");
    }

    #[test]
    #[ignore = "needs the real model, and measures"]
    fn the_longest_lines_can_be_stopped() {
        let m = real_model().0;
        let w = Weights::of(&m, "writer");
        let reward = Reward::new(&m, 3.0);
        let [_, line] = shortest_and_longest();
        let threads = std::thread::available_parallelism().unwrap().get();
        let (_, slowest) = slowest_stop(&[&line; 16], |lines, stop| {
            let mut g = w.zeros_like();
            super::learn_step(&w, lines, 1.0, reward.as_ref(), threads, stop, &mut g).map(drop)
        });
        assert!(slowest.as_secs_f64() < 0.5, "{slowest:?}");
    }

    #[test]
    #[ignore = "needs the real model, and measures"]
    fn speed_of_a_step() {
        let m = real_model().0;
        let w = Weights::of(&m, "writer");
        for weight in [0.0, 3.0] {
            println!("reward {weight}");
            let reward = Reward::new(&m, weight);
            speed(&w, |w, lines, threads, g| {
                super::learn_step(w, lines, 1.0, reward.as_ref(), threads, &NEVER, g).unwrap();
            });
        }
    }
}
