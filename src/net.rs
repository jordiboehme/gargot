//! The arithmetic both networks share: a layer, an LSTM cell, both for several
//! rows at once, and the random numbers.

use crate::kernel::Panels;
use crate::model::{Model, Tensor};

/// A layer `weight * x + bias`.
pub(crate) struct Linear<'a> {
    weight: &'a Panels,
    bias: &'a Tensor,
}

impl<'a> Linear<'a> {
    pub(crate) fn new(m: &'a Model, name: &str) -> Self {
        Self {
            weight: m.panels(&format!("{name}.weight")),
            bias: m.tensor(&format!("{name}.bias")),
        }
    }

    /// The layer for each of the `rows` in `x`, row after row.
    pub(crate) fn run(&self, rows: usize, x: &[f32]) -> Vec<f32> {
        let mut y = self.bias.data.repeat(rows);
        self.weight.add_product(rows, x, &mut y);
        y
    }
}

/// An LSTM cell: its weights, and the sum of its two biases.
pub(crate) struct Cell<'a> {
    input: &'a Panels,
    memory: &'a Panels,
    bias: Vec<f32>,
}

/// What an LSTM cell remembers between two steps, for several rows.
pub(crate) struct CellState {
    pub h: Vec<f32>,
    c: Vec<f32>,
}

impl CellState {
    /// Forgets the rows from `rows` on, each `size` long.
    pub(crate) fn truncate(&mut self, rows: usize, size: usize) {
        self.h.truncate(rows * size);
        self.c.truncate(rows * size);
    }

    /// Forgets one row. The last one takes its place.
    pub(crate) fn swap_remove(&mut self, row: usize, size: usize) {
        swap_remove_row(&mut self.h, row, size);
        swap_remove_row(&mut self.c, row, size);
    }
}

/// Removes a row of `size` numbers. The last one takes its place.
pub(crate) fn swap_remove_row(v: &mut Vec<f32>, row: usize, size: usize) {
    let last = v.len() - size;
    v.copy_within(last.., row * size);
    v.truncate(last);
}

impl<'a> Cell<'a> {
    /// The cell whose tensors are `{prefix}.weight_ih{suffix}` and so on.
    pub(crate) fn new(m: &'a Model, prefix: &str, suffix: &str) -> Self {
        let name = |part: &str| format!("{prefix}.{part}{suffix}");
        let (a, b) = (m.tensor(&name("bias_ih")), m.tensor(&name("bias_hh")));
        Self {
            input: m.panels(&name("weight_ih")),
            memory: m.panels(&name("weight_hh")),
            bias: a.data.iter().zip(&b.data).map(|(a, b)| a + b).collect(),
        }
    }

    /// How many numbers it remembers for a row.
    pub(crate) fn size(&self) -> usize {
        self.bias.len() / 4
    }

    pub(crate) fn start(&self, rows: usize) -> CellState {
        let zeros = vec![0.0; rows * self.size()];
        CellState {
            h: zeros.clone(),
            c: zeros,
        }
    }

    /// One step for each of the `rows` in `x`. The gates lie in the order
    /// input, forget, cell, output.
    pub(crate) fn step(&self, rows: usize, x: &[f32], state: &mut CellState) {
        let mut gates = self.bias.repeat(rows);
        self.input.add_product(rows, x, &mut gates);
        self.memory.add_product(rows, &state.h, &mut gates);
        let n = self.size();
        let memory = state.h.chunks_exact_mut(n).zip(state.c.chunks_exact_mut(n));
        for (gates, (h, c)) in gates.chunks_exact(4 * n).zip(memory) {
            for i in 0..n {
                let kept = sigmoid(gates[n + i]) * c[i];
                c[i] = kept + sigmoid(gates[i]) * gates[2 * n + i].tanh();
                h[i] = sigmoid(gates[3 * n + i]) * c[i].tanh();
            }
        }
    }
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Random numbers (SplitMix64): the same seed gives the same numbers.
#[derive(Debug, Clone)]
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The seed for one of several things done with `seed`.
    pub(crate) fn derive(seed: u64, index: u64) -> u64 {
        Rng(seed ^ index.wrapping_mul(0xD6E8_FEB8_6659_FD93)).next()
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// From 0 up to, but not, 1.
    pub(crate) fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// From `-spread` to `spread`.
    pub(crate) fn around(&mut self, spread: f64) -> f64 {
        (2.0 * self.uniform() - 1.0) * spread
    }

    /// A normal number with mean 0 and deviation 1.
    pub(crate) fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_row_takes_the_place() {
        let mut v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        swap_remove_row(&mut v, 0, 2);
        assert_eq!(v, [5.0, 6.0, 3.0, 4.0]);
        swap_remove_row(&mut v, 1, 2);
        assert_eq!(v, [5.0, 6.0]);
        swap_remove_row(&mut v, 0, 2);
        assert!(v.is_empty());
    }

    #[test]
    fn random_numbers_have_the_right_spread() {
        let mut rng = Rng::new(7);
        let all: Vec<f64> = (0..20_000).map(|_| rng.normal()).collect();
        let mean = all.iter().sum::<f64>() / 2e4;
        let variance = all.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 2e4;
        assert!(mean.abs() < 0.03, "{mean}");
        assert!((variance - 1.0).abs() < 0.04, "{variance}");
        assert!((0..1000).all(|_| rng.around(0.5).abs() <= 0.5));
        assert_ne!(Rng::derive(1, 0), Rng::derive(1, 1));
        assert_ne!(Rng::derive(1, 0), Rng::derive(2, 0));
    }
}
