//! The arithmetic both networks share: a matrix times a vector, an LSTM
//! cell, and the random numbers.

use crate::model::{Model, Tensor};

/// The numbers worked on at once.
const BLOCK: usize = 16;

/// The sum of the products of `a` and `b`. Written in blocks, so the
/// compiler uses vector instructions. Not `mul_add`: without the FMA
/// target feature (x64 builds) that calls a slow function per number.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a_blocks, a_rest) = a.as_chunks::<BLOCK>();
    let (b_blocks, b_rest) = b.as_chunks::<BLOCK>();
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(x, y)| x * y).sum();
    let mut sums = [0.0; BLOCK];
    for (x, y) in a_blocks.iter().zip(b_blocks) {
        for i in 0..BLOCK {
            sums[i] += x[i] * y[i];
        }
    }
    rest + sums.iter().sum::<f32>()
}

impl Tensor {
    /// Adds `self * x` to `y`.
    pub(crate) fn add_product(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!((x.len(), y.len()), (self.cols, self.rows));
        for (row, y) in self.data.chunks_exact(self.cols).zip(y) {
            *y += dot(row, x);
        }
    }
}

/// A layer `weight * x + bias`.
pub(crate) struct Linear<'a> {
    weight: &'a Tensor,
    bias: &'a Tensor,
}

impl<'a> Linear<'a> {
    pub(crate) fn new(m: &'a Model, name: &str) -> Self {
        Self {
            weight: m.tensor(&format!("{name}.weight")),
            bias: m.tensor(&format!("{name}.bias")),
        }
    }

    pub(crate) fn run(&self, x: &[f32]) -> Vec<f32> {
        let mut y = self.bias.data.clone();
        self.weight.add_product(x, &mut y);
        y
    }
}

/// An LSTM cell: its weights, and the sum of its two biases.
pub(crate) struct Cell<'a> {
    input: &'a Tensor,
    memory: &'a Tensor,
    bias: Vec<f32>,
}

/// What an LSTM cell remembers between two steps.
#[derive(Clone)]
pub(crate) struct CellState {
    pub h: Vec<f32>,
    c: Vec<f32>,
}

impl<'a> Cell<'a> {
    /// The cell whose tensors are `{prefix}.weight_ih{suffix}` and so on.
    pub(crate) fn new(m: &'a Model, prefix: &str, suffix: &str) -> Self {
        let part = |name: &str| m.tensor(&format!("{prefix}.{name}{suffix}"));
        let bias = part("bias_ih").data.iter().zip(&part("bias_hh").data);
        Self {
            input: part("weight_ih"),
            memory: part("weight_hh"),
            bias: bias.map(|(a, b)| a + b).collect(),
        }
    }

    pub(crate) fn start(&self) -> CellState {
        let zeros = vec![0.0; self.memory.cols];
        CellState {
            h: zeros.clone(),
            c: zeros,
        }
    }

    /// One step. The gates lie in the order input, forget, cell, output.
    pub(crate) fn step(&self, x: &[f32], state: &mut CellState) {
        let mut gates = self.bias.clone();
        self.input.add_product(x, &mut gates);
        self.memory.add_product(&state.h, &mut gates);
        let n = state.h.len();
        for i in 0..n {
            let kept = sigmoid(gates[n + i]) * state.c[i];
            state.c[i] = kept + sigmoid(gates[i]) * gates[2 * n + i].tanh();
            state.h[i] = sigmoid(gates[3 * n + i]) * state.c[i].tanh();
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
    fn dot_takes_every_number() {
        for n in [0, 1, 15, 16, 17, 40] {
            let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
            let expected: f32 = a.iter().map(|v| 2.0 * v).sum();
            assert_eq!(dot(&a, &vec![2.0; n]), expected, "{n}");
        }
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
