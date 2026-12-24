//! The network that writes: Graves' handwriting synthesis. It makes one pen
//! step at a time, looks at the letter it is writing through a soft window
//! over the text, and says when the text is done.

use std::sync::atomic::{AtomicBool, Ordering};

use kurbo::Point;

use crate::model::Model;
use crate::net::{Cell, CellState, Linear, Rng, sigmoid};

/// No real pen step is near this, in standard units.
const LARGEST_STEP: f32 = 1e4;

/// What the network wrote.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Ink {
    pub points: Vec<InkPoint>,
}

/// One pen step, in the network's standard units (before mean and std).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct InkPoint {
    pub dx: f32,
    pub dy: f32,
    /// The pen lifts after this point.
    pub lift: bool,
    /// The letter of the text the network looked at most.
    pub letter: usize,
}

impl Ink {
    /// Where each point lies, in the units after mean and std: x right, y
    /// down, from where the pen started.
    pub(crate) fn positions(&self, m: &Model) -> Vec<Point> {
        let (mean, std) = (m.header().mean, m.header().std);
        let mut at = Point::ORIGIN;
        self.points
            .iter()
            .map(|p| {
                at.x += f64::from(p.dx * std[0] + mean[0]);
                at.y += f64::from(p.dy * std[1] + mean[1]);
                at
            })
            .collect()
    }
}

/// The writing network with its tensors looked up.
pub(crate) struct Writer<'a> {
    first: Cell<'a>,
    second: Cell<'a>,
    window: Linear<'a>,
    output: Linear<'a>,
    letters: usize,
    attention: usize,
    mixtures: usize,
}

/// What the network remembers between two steps.
pub(crate) struct State {
    first: CellState,
    second: CellState,
    /// The mix of letters it looks at.
    window: Vec<f32>,
    /// Where each part of the window stands in the text.
    kappa: Vec<f32>,
}

impl<'a> Writer<'a> {
    pub(crate) fn new(m: &'a Model) -> Self {
        Self {
            first: Cell::new(m, "writer.lstm1", ""),
            second: Cell::new(m, "writer.lstm2", ""),
            window: Linear::new(m, "writer.window_layer"),
            output: Linear::new(m, "writer.output_layer"),
            letters: m.alphabet().len(),
            attention: m.header().attention,
            mixtures: m.header().mixtures,
        }
    }

    pub(crate) fn start(&self) -> State {
        State {
            first: self.first.start(),
            second: self.second.start(),
            window: vec![0.0; self.letters],
            kappa: vec![0.0; self.attention],
        }
    }

    /// One step after the pen step `x` (dx, dy, lift): the raw output, and
    /// how much each letter of `text` was looked at, with one more place at
    /// the end for "past the text".
    pub(crate) fn step(&self, text: &[usize], x: [f32; 3], s: &mut State) -> (Vec<f32>, Vec<f32>) {
        self.first.step(&[&x[..], &s.window].concat(), &mut s.first);
        let p = self.window.run(&s.first.h);
        let (height, rest) = p.split_at(self.attention);
        let (sharpness, advance) = rest.split_at(self.attention);
        for (kappa, k) in s.kappa.iter_mut().zip(advance) {
            *kappa += k.exp();
        }
        let phi: Vec<f32> = (1..=text.len() + 1)
            .map(|u| {
                (0..self.attention)
                    .map(|i| {
                        let away = s.kappa[i] - u as f32;
                        height[i].exp() * (-sharpness[i].exp() * away * away).exp()
                    })
                    .sum()
            })
            .collect();
        s.window.fill(0.0);
        for (letter, weight) in text.iter().zip(&phi) {
            s.window[*letter] += weight;
        }
        self.second
            .step(&[&x[..], &s.window, &s.first.h].concat(), &mut s.second);
        let out = self.output.run(&[&s.first.h[..], &s.second.h].concat());
        (out, phi)
    }

    /// A pen step drawn from the network's output. A larger `bias` keeps
    /// closer to what the network thinks most likely, so it is neater.
    fn draw(&self, out: &[f32], bias: f32, rng: &mut Rng) -> [f32; 3] {
        let m = self.mixtures;
        let of = |kind: usize| &out[1 + kind * m..1 + (kind + 1) * m];
        let top = of(0).iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = of(0)
            .iter()
            .map(|p| ((p - top) * (1.0 + bias)).exp())
            .collect();
        let mut left = rng.uniform() as f32 * weights.iter().sum::<f32>();
        let mut pick = 0;
        while pick + 1 < m && left > weights[pick] {
            left -= weights[pick];
            pick += 1;
        }
        let (z1, z2) = (rng.normal() as f32, rng.normal() as f32);
        let rho = of(5)[pick].tanh();
        let across = rho * z1 + (1.0 - rho * rho).max(0.0).sqrt() * z2;
        let lift = rng.uniform() < f64::from(sigmoid(out[0]));
        [
            of(1)[pick] + (of(3)[pick] - bias).exp() * z1,
            of(2)[pick] + (of(4)[pick] - bias).exp() * across,
            f32::from(u8::from(lift)),
        ]
    }
}

/// Writes `text` (numbers of the alphabet) once. `None` when `cancel` was
/// set meanwhile.
pub(crate) fn write(
    m: &Model,
    text: &[usize],
    bias: f32,
    seed: u64,
    cancel: &AtomicBool,
) -> Option<Ink> {
    let mut points = Vec::new();
    if text.is_empty() {
        return Some(Ink { points });
    }
    let writer = Writer::new(m);
    let mut state = writer.start();
    let mut rng = Rng::new(seed);
    let mut x = [0.0; 3];
    let mut past = 0;
    while points.len() < 40 * text.len() + 200 {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let (out, phi) = writer.step(text, x, &mut state);
        x = writer.draw(&out, bias, &mut rng);
        // Only a senseless model gets here. What it wrote so far is kept.
        if !x.iter().all(|v| v.abs() < LARGEST_STEP) {
            break;
        }
        let (end, letters) = phi.split_last()?;
        let (letter, most) = letters
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))?;
        points.push(InkPoint {
            dx: x[0],
            dy: x[1],
            lift: x[2] > 0.5,
            letter,
        });
        past = if end > most { past + 1 } else { 0 };
        if past == 3 {
            points.truncate(points.len() - 2);
            break;
        }
    }
    Some(Ink { points })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{real_model, tiny, tiny_reference};

    fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn the_tiny_writer_matches_pytorch() {
        let (m, r) = (tiny(), tiny_reference());
        let writer = Writer::new(&m);
        let mut state = writer.start();
        for (i, x) in r.steps.iter().enumerate() {
            let (out, phi) = writer.step(&r.text, *x, &mut state);
            assert!(largest_difference(&out, &r.out[i]) < 1e-4, "step {i}");
            assert!(largest_difference(&phi, &r.phi[i]) < 1e-4, "step {i}");
        }
    }

    #[test]
    fn the_same_seed_writes_the_same() {
        let m = tiny();
        let go = |seed| write(&m, &[1, 2, 3], 1.0, seed, &AtomicBool::new(false)).unwrap();
        assert_eq!(go(5), go(5));
        assert_ne!(go(5), go(6));
    }

    #[test]
    fn positions_add_up_the_steps() {
        let point = |dx, dy| InkPoint {
            dx,
            dy,
            lift: false,
            letter: 0,
        };
        let ink = Ink {
            points: vec![point(1.0, 0.0), point(1.0, -1.0)],
        };
        // The tiny model: mean 0.5 and 0.1, deviation 2 and 3.
        let found = ink.positions(&tiny());
        for (a, b) in found.iter().zip([(2.5, 0.1), (5.0, -2.8)]) {
            assert!(a.distance(b.into()) < 1e-6, "{found:?}");
        }
    }

    #[test]
    fn cancel_stops_it() {
        assert_eq!(
            write(&tiny(), &[1, 2], 1.0, 1, &AtomicBool::new(true)),
            None
        );
    }

    #[test]
    fn it_always_ends() {
        let m = tiny();
        for seed in 0..20 {
            let ink = write(&m, &[1, 2, 0, 3], 0.3, seed, &AtomicBool::new(false)).unwrap();
            assert!(ink.points.len() <= 40 * 4 + 200, "{seed}");
            assert!(ink.points.iter().all(|p| p.letter < 4), "{seed}");
        }
        let nothing = write(&m, &[], 1.0, 1, &AtomicBool::new(false)).unwrap();
        assert!(nothing.points.is_empty());
    }

    #[test]
    #[ignore = "needs the real model in f32 and reference.bin next to it"]
    fn the_real_writer_matches_pytorch() {
        let (m, folder) = real_model();
        let expected: Vec<f32> = std::fs::read(folder.join("reference.bin"))
            .unwrap()
            .as_chunks()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let text: Vec<usize> = "Hello from Rust"
            .chars()
            .map(|c| m.alphabet().iter().position(|a| *a == c).unwrap())
            .collect();
        let writer = Writer::new(&m);
        let mut state = writer.start();
        let mut found = Vec::new();
        for i in 0..300 {
            let t = f64::from(i);
            let x = [
                (t * 0.37).sin(),
                (t * 0.61).cos(),
                f64::from(u8::from(i % 17 == 0)),
            ];
            found.extend(writer.step(&text, x.map(|v| v as f32), &mut state).0);
        }
        assert_eq!(found.len(), 36_300);
        let off = largest_difference(&found, &expected);
        println!("largest difference {off}");
        assert!(off < 1e-3, "{off}");
    }
}
