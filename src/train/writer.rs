//! The learning step of the network that writes: how well it predicts each
//! pen step of a line from the steps before, and the gradient for that. The
//! numbers in brackets are the equations in Graves 2013.

use std::sync::atomic::AtomicBool;

use super::cell::{Cell, Layer, Trace, go_on, log_sum};
use super::sample::Line;
use super::weights::{Weights, share_lines};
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
}

/// The loss of `lines` without a gradient. `None` when `stop` was set
/// meanwhile.
pub(crate) fn loss(
    w: &Weights,
    lines: &[&Line],
    threads: usize,
    stop: &AtomicBool,
) -> Option<Loss> {
    go(w, lines, 0.0, threads, stop, None)
}

/// The loss of `lines`. Adds to `g` the gradient of
/// `(pen + lift_weight * lift) / points`. `None` when `stop` was set meanwhile.
pub(crate) fn learn_step(
    w: &Weights,
    lines: &[&Line],
    lift_weight: f32,
    threads: usize,
    stop: &AtomicBool,
    g: &mut Weights,
) -> Option<Loss> {
    go(w, lines, lift_weight, threads, stop, Some(g))
}

fn go(
    w: &Weights,
    lines: &[&Line],
    lift_weight: f32,
    threads: usize,
    stop: &AtomicBool,
    g: Option<&mut Weights>,
) -> Option<Loss> {
    let net = Net::new(w);
    let points: usize = lines.iter().map(|line| line.steps.len()).sum();
    // What a point counts in the gradient: its pen step and its lift.
    let share = 1.0 / points.max(1) as f32;
    let shares = [share, share * lift_weight];
    let one = |line: &Line, g: Option<&mut Weights>| net.line(line, shares, stop, g);
    let all = share_lines(lines, threads, g, &one)?;
    Some(Loss {
        pen: all.iter().map(|l| l[0]).sum(),
        lift: all.iter().map(|l| l[1]).sum(),
        points,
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

    /// The loss of the pen steps and of the lifts of one line. With `g`, adds
    /// the gradient, in which they count as much as `shares` says. `None` when
    /// `stop` was set meanwhile; then the gradient is not whole.
    fn line(
        &self,
        line: &Line,
        shares: [f32; 2],
        stop: &AtomicBool,
        g: Option<&mut Weights>,
    ) -> Option<[f64; 2]> {
        let mut passed = self.forward(line, stop)?;
        let size = passed.out.len() / line.steps.len().max(1);
        let mut d = vec![0.0; if g.is_some() { passed.out.len() } else { 0 }];
        let mut ds = d.chunks_exact_mut(size.max(1));
        let mut sum = [0.0; 2];
        for (out, step) in passed.out.chunks_exact(size.max(1)).zip(&line.steps) {
            let found = point_loss(out, *step, ds.next().map(|d| (d, shares)));
            sum[0] += f64::from(found[0]);
            sum[1] += f64::from(found[1]);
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
        largest_error, points_until_finished, shortest_and_longest, slope, slowest_stop, speed,
        tiny_training, wavy_line,
    };

    static NEVER: AtomicBool = AtomicBool::new(false);

    fn loss(w: &Weights, lines: &[&Line], threads: usize) -> Loss {
        super::loss(w, lines, threads, &NEVER).unwrap()
    }

    fn learn_step(
        w: &Weights,
        lines: &[&Line],
        lift_weight: f32,
        threads: usize,
        g: &mut Weights,
    ) -> Loss {
        super::learn_step(w, lines, lift_weight, threads, &NEVER, g).unwrap()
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
        assert!(g.0.values().flat_map(|t| &t.data).all(|v| *v == 0.0));
    }

    /// Not only between two lines: one can be long. Each cell goes there and
    /// back.
    #[test]
    fn a_line_can_be_stopped_at_every_point() {
        let w = Weights::of(&tiny(), "writer");
        let net = Net::new(&w);
        let line = wavy_line(5, 30, 1);
        let points = points_until_finished(|stop| {
            net.line(&line, [1.0; 2], stop, Some(&mut w.zeros_like()))
                .map(drop)
        });
        assert!(points >= 4 * 30, "{points}");
    }

    #[test]
    #[ignore = "needs the real model, and measures"]
    fn the_longest_lines_can_be_stopped() {
        let w = Weights::of(&real_model().0, "writer");
        let [_, line] = shortest_and_longest();
        let threads = std::thread::available_parallelism().unwrap().get();
        let (_, slowest) = slowest_stop(&[&line; 16], |lines, stop| {
            super::learn_step(&w, lines, 1.0, threads, stop, &mut w.zeros_like()).map(drop)
        });
        assert!(slowest.as_secs_f64() < 0.5, "{slowest:?}");
    }

    #[test]
    #[ignore = "needs the real model, and measures"]
    fn speed_of_a_step() {
        let w = Weights::of(&real_model().0, "writer");
        speed(&w, |w, lines, threads, g| {
            learn_step(w, lines, 1.0, threads, g);
        });
    }
}
