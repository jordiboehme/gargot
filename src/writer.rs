//! The network that writes: Graves' handwriting synthesis. It makes one pen
//! step at a time, looks at the letter it is writing through a soft window
//! over the text, and says when the text is done.

use std::sync::atomic::{AtomicBool, Ordering};

use kurbo::Point;

use crate::model::Model;
use crate::net::{Cell, CellState, Linear, Rng, sigmoid, swap_remove_row};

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

/// What the network remembers between two steps, for every text it writes.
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

    pub(crate) fn start(&self, rows: usize) -> State {
        State {
            first: self.first.start(rows),
            second: self.second.start(rows),
            window: vec![0.0; rows * self.letters],
            kappa: vec![0.0; rows * self.attention],
        }
    }

    /// One step of each of the `texts` after its pen step in `x` (dx, dy,
    /// lift): the raw outputs, text after text, and how much each letter of
    /// a text was looked at, with one more place at the end for "past the
    /// text".
    pub(crate) fn step(
        &self,
        texts: &[&[usize]],
        x: &[[f32; 3]],
        s: &mut State,
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let rows = texts.len();
        let input = side_by_side(rows, &[x.as_flattened(), &s.window]);
        self.first.step(rows, &input, &mut s.first);
        let p = self.window.run(rows, &s.first.h);
        let looked_at = texts
            .iter()
            .zip(p.chunks_exact(3 * self.attention))
            .zip(s.kappa.chunks_exact_mut(self.attention))
            .zip(s.window.chunks_exact_mut(self.letters))
            .map(|(((text, p), kappa), window)| look(text, p, kappa, window))
            .collect();
        let input = side_by_side(rows, &[x.as_flattened(), &s.window, &s.first.h]);
        self.second.step(rows, &input, &mut s.second);
        let both = side_by_side(rows, &[&s.first.h, &s.second.h]);
        (self.output.run(rows, &both), looked_at)
    }

    /// Forgets a text that is done. The last one takes its place.
    fn swap_remove(&self, row: usize, s: &mut State) {
        s.first.swap_remove(row, self.first.size());
        s.second.swap_remove(row, self.second.size());
        swap_remove_row(&mut s.window, row, self.letters);
        swap_remove_row(&mut s.kappa, row, self.attention);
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

/// Moves the soft window over `text` by its parameters `p`, and gives how
/// much each letter is looked at, with one more place for "past the text".
pub(crate) fn look(text: &[usize], p: &[f32], kappa: &mut [f32], window: &mut [f32]) -> Vec<f32> {
    let attention = kappa.len();
    let (height, rest) = p.split_at(attention);
    let (sharpness, advance) = rest.split_at(attention);
    for (kappa, k) in kappa.iter_mut().zip(advance) {
        *kappa += k.exp();
    }
    let phi: Vec<f32> = (1..=text.len() + 1)
        .map(|u| {
            (0..attention)
                .map(|i| {
                    let away = kappa[i] - u as f32;
                    height[i].exp() * (-sharpness[i].exp() * away * away).exp()
                })
                .sum()
        })
        .collect();
    window.fill(0.0);
    for (letter, weight) in text.iter().zip(&phi) {
        window[*letter] += weight;
    }
    phi
}

/// Joins the first rows of all `parts`, then the second ones and so on.
pub(crate) fn side_by_side(rows: usize, parts: &[&[f32]]) -> Vec<f32> {
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
    for row in 0..rows {
        for part in parts {
            let size = part.len() / rows;
            out.extend_from_slice(&part[row * size..(row + 1) * size]);
        }
    }
    out
}

/// A text that is being written.
struct Try {
    /// Its place among the texts.
    index: usize,
    points: Vec<InkPoint>,
    rng: Rng,
    /// For how many steps the network looked past the text.
    past: usize,
}

impl Try {
    /// Takes one pen step. False when the text is done.
    fn go_on(&mut self, x: [f32; 3], phi: &[f32]) -> bool {
        // Only a senseless model gets here. What it wrote so far is kept.
        if !x.iter().all(|v| v.abs() < LARGEST_STEP) {
            return false;
        }
        let letters = phi.len() - 1;
        let most = phi[..letters].iter().enumerate();
        let Some((letter, most)) = most.max_by(|a, b| a.1.total_cmp(b.1)) else {
            return false;
        };
        self.points.push(InkPoint {
            dx: x[0],
            dy: x[1],
            lift: x[2] > 0.5,
            letter,
        });
        self.past = if phi[letters] > *most {
            self.past + 1
        } else {
            0
        };
        if self.past == 3 {
            self.points.truncate(self.points.len() - 2);
            return false;
        }
        self.points.len() < 40 * letters + 200
    }
}

/// Writes each of the `texts` (numbers of the alphabet) once, with its own
/// seed. A text comes out the same whatever is written beside it. `None` when
/// `cancel` was set meanwhile.
pub(crate) fn write_many(
    m: &Model,
    texts: &[&[usize]],
    bias: f32,
    seeds: &[u64],
    cancel: &AtomicBool,
) -> Option<Vec<Ink>> {
    let mut done: Vec<Ink> = texts.iter().map(|_| Ink { points: Vec::new() }).collect();
    let all = texts.iter().zip(seeds).enumerate();
    let mut tries: Vec<Try> = all
        .filter(|(_, (text, _))| !text.is_empty())
        .map(|(index, (_, seed))| Try {
            index,
            points: Vec::new(),
            rng: Rng::new(*seed),
            past: 0,
        })
        .collect();
    let writer = Writer::new(m);
    let mut state = writer.start(tries.len());
    let mut texts: Vec<&[usize]> = tries.iter().map(|t| texts[t.index]).collect();
    let mut x = vec![[0.0; 3]; tries.len()];
    while !tries.is_empty() {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let (out, looked_at) = writer.step(&texts, &x, &mut state);
        let size = out.len() / tries.len();
        // From the last to the first, as the last takes the place of one
        // that is done.
        for row in (0..tries.len()).rev() {
            let out = &out[row * size..(row + 1) * size];
            x[row] = writer.draw(out, bias, &mut tries[row].rng);
            if !tries[row].go_on(x[row], &looked_at[row]) {
                let finished = tries.swap_remove(row);
                done[finished.index].points = finished.points;
                texts.swap_remove(row);
                x.swap_remove(row);
                writer.swap_remove(row, &mut state);
            }
        }
    }
    Some(done)
}

/// Writes one text.
#[cfg(test)]
pub(crate) fn write(m: &Model, text: &[usize], bias: f32, seed: u64) -> Ink {
    let all = write_many(m, &[text], bias, &[seed], &AtomicBool::new(false));
    all.and_then(|mut all| all.pop()).expect("nobody cancels")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{real_model, senseless, tiny, tiny_reference};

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
        let mut state = writer.start(1);
        for (i, x) in r.steps.iter().enumerate() {
            let (out, phi) = writer.step(&[&r.text], &[*x], &mut state);
            assert!(largest_difference(&out, &r.out[i]) < 1e-4, "step {i}");
            assert!(largest_difference(&phi[0], &r.phi[i]) < 1e-4, "step {i}");
        }
    }

    #[test]
    fn the_same_seed_writes_the_same() {
        let m = tiny();
        let go = |seed| write(&m, &[1, 2, 3], 1.0, seed);
        assert_eq!(go(5), go(5));
        assert_ne!(go(5), go(6));
    }

    /// These texts take different numbers of steps, so some end while others
    /// go on.
    #[test]
    fn side_by_side_writes_the_same() {
        let texts: [&[usize]; 5] = [&[1, 2, 3], &[2], &[], &[1, 2, 0, 3], &[3, 3]];
        for m in [tiny(), senseless()] {
            let together =
                write_many(&m, &texts, 0.8, &[0, 1, 2, 3, 4], &AtomicBool::new(false)).unwrap();
            assert_eq!(together.len(), 5);
            for (seed, (text, ink)) in texts.iter().zip(&together).enumerate() {
                let alone = write(&m, text, 0.8, seed as u64);
                assert_eq!(*ink, alone, "{text:?}");
            }
        }
        let long = write_many(
            &tiny(),
            &texts,
            0.8,
            &[0, 1, 2, 3, 4],
            &AtomicBool::new(false),
        )
        .unwrap();
        let mut lengths: Vec<usize> = long.iter().map(|i| i.points.len()).collect();
        lengths.dedup();
        assert!(lengths.len() > 2, "{lengths:?}");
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
            write_many(&tiny(), &[&[1, 2]], 1.0, &[1], &AtomicBool::new(true)),
            None
        );
    }

    #[test]
    fn it_always_ends() {
        let m = tiny();
        for seed in 0..20 {
            let ink = write(&m, &[1, 2, 0, 3], 0.3, seed);
            assert!(ink.points.len() <= 40 * 4 + 200, "{seed}");
            assert!(ink.points.iter().all(|p| p.letter < 4), "{seed}");
        }
        let nothing = write(&m, &[], 1.0, 1);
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
        let mut state = writer.start(1);
        let mut found = Vec::new();
        for i in 0..300 {
            let t = f64::from(i);
            let x = [
                (t * 0.37).sin(),
                (t * 0.61).cos(),
                f64::from(u8::from(i % 17 == 0)),
            ];
            found.extend(writer.step(&[&text], &[x.map(|v| v as f32)], &mut state).0);
        }
        assert_eq!(found.len(), 36_300);
        let off = largest_difference(&found, &expected);
        println!("largest difference {off}");
        assert!(off < 1e-3, "{off}");
    }
}
