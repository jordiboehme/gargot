//! The parts both networks learn with: a layer and an LSTM cell that go
//! through a whole line and then back. They compute what [`crate::net`]
//! does, but keep what the way back needs.
//!
//! On the way back `d` always means: how much the loss grows with a number.

use std::sync::atomic::{AtomicBool, Ordering};

use super::weights::Weights;
use crate::kernel::{Factor, add_outer};
use crate::net::sigmoid;

/// `ln` of the sum of `exp` of all `v`, also where `exp` alone would be too
/// large or too small.
pub(crate) fn log_sum(v: &[f32]) -> f32 {
    let top = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if top == f32::NEG_INFINITY {
        return top;
    }
    top + v.iter().map(|v| (v - top).exp()).sum::<f32>().ln()
}

/// `None` when `stop` was set. Asked at every point, as a line can be long.
pub(crate) fn go_on(stop: &AtomicBool) -> Option<()> {
    #[cfg(test)]
    super::testing::count_point(stop);
    (!stop.load(Ordering::Relaxed)).then_some(())
}

/// One matrix of the weights, for the way there and the way back.
struct Matrix {
    name: String,
    there: Factor,
    back: Factor,
}

impl Matrix {
    fn new(w: &Weights, name: String) -> Matrix {
        let weight = w.get(&name);
        Matrix {
            there: Factor::new(weight),
            back: Factor::turned(weight),
            name,
        }
    }

    /// Adds the gradient of the matrix, which made outputs from `x`.
    fn learn(&self, rows: usize, d: &[f32], x: &[f32], g: &mut Weights) {
        add_outer(d, x, rows, g.get_mut(&self.name));
    }
}

/// Adds the gradient of a bias: the sum of the rows of `d`.
fn learn_bias(name: &str, d: &[f32], g: &mut Weights) {
    let bias = &mut g.get_mut(name).data;
    for d in d.chunks_exact(bias.len()) {
        for (bias, d) in bias.iter_mut().zip(d) {
            *bias += d;
        }
    }
}

/// A layer `weight * x + bias`.
pub(crate) struct Layer {
    weight: Matrix,
    bias: Vec<f32>,
    bias_name: String,
}

impl Layer {
    pub(crate) fn new(w: &Weights, name: &str) -> Layer {
        let bias_name = format!("{name}.bias");
        Layer {
            weight: Matrix::new(w, format!("{name}.weight")),
            bias: w.get(&bias_name).data.clone(),
            bias_name,
        }
    }

    /// The layer for each of the `rows` in `x`.
    pub(crate) fn run(&self, rows: usize, x: &[f32]) -> Vec<f32> {
        let mut y = self.bias.repeat(rows);
        self.weight.there.add_product(rows, x, &mut y);
        y
    }

    /// Adds to `dx` what the input did to the loss.
    pub(crate) fn back(&self, rows: usize, d: &[f32], dx: &mut [f32]) {
        self.weight.back.add_product(rows, d, dx);
    }

    /// Adds the gradient of the layer, which got `x`.
    pub(crate) fn learn(&self, rows: usize, d: &[f32], x: &[f32], g: &mut Weights) {
        self.weight.learn(rows, d, x, g);
        learn_bias(&self.bias_name, d, g);
    }
}

/// An LSTM cell.
pub(crate) struct Cell {
    input: Matrix,
    memory: Matrix,
    /// The sum of its two biases.
    bias: Vec<f32>,
    bias_names: [String; 2],
}

/// What a cell did with each point of a line.
pub(crate) struct Trace {
    /// The gates in the order input, forget, cell, output, each `size` long.
    /// The way back puts `d` of their sums, before sigmoid and tanh, in
    /// their place.
    gates: Vec<f32>,
    /// What it remembers. The first row is from before the first point.
    c: Vec<f32>,
    h: Vec<f32>,
    size: usize,
}

impl Trace {
    /// The outputs, a row for each point.
    pub(crate) fn outputs(&self) -> &[f32] {
        &self.h[self.size..]
    }

    /// The output for the point `t`.
    pub(crate) fn output(&self, t: usize) -> &[f32] {
        &self.outputs()[t * self.size..][..self.size]
    }
}

/// What a point did to the loss through what the cell remembered of it.
pub(crate) struct Carry {
    h: Vec<f32>,
    c: Vec<f32>,
}

/// The four gates in `row`.
fn four(row: &mut [f32], size: usize) -> [&mut [f32]; 4] {
    let mut parts = row.chunks_exact_mut(size);
    std::array::from_fn(|_| parts.next().expect("there are four gates"))
}

impl Cell {
    /// The cell whose tensors are `{prefix}.weight_ih{suffix}` and so on.
    pub(crate) fn new(w: &Weights, prefix: &str, suffix: &str) -> Cell {
        let name = |part: &str| format!("{prefix}.{part}{suffix}");
        let bias_names = [name("bias_ih"), name("bias_hh")];
        let [a, b] = [0, 1].map(|i: usize| &w.get(&bias_names[i]).data);
        Cell {
            input: Matrix::new(w, name("weight_ih")),
            memory: Matrix::new(w, name("weight_hh")),
            bias: a.iter().zip(b).map(|(a, b)| a + b).collect(),
            bias_names,
        }
    }

    pub(crate) fn size(&self) -> usize {
        self.bias.len() / 4
    }

    /// A trace for a line of `points`, before the first step.
    pub(crate) fn start(&self, points: usize) -> Trace {
        let size = self.size();
        Trace {
            gates: self.bias.repeat(points),
            c: vec![0.0; (points + 1) * size],
            h: vec![0.0; (points + 1) * size],
            size,
        }
    }

    /// Goes through a line whose inputs `x` are all known. `None` when `stop`
    /// was set meanwhile.
    pub(crate) fn run(&self, points: usize, x: &[f32], stop: &AtomicBool) -> Option<Trace> {
        go_on(stop)?;
        let mut trace = self.start(points);
        self.input.there.add_product(points, x, &mut trace.gates);
        for t in 0..points {
            go_on(stop)?;
            self.remember(t, &mut trace);
        }
        Some(trace)
    }

    /// Takes the point `t` with its input `x`.
    pub(crate) fn step(&self, t: usize, x: &[f32], trace: &mut Trace) {
        let gates = &mut trace.gates[t * 4 * trace.size..][..4 * trace.size];
        self.input.there.add_product(1, x, gates);
        self.remember(t, trace);
    }

    /// The rest of a step, after the input was added to the gates.
    fn remember(&self, t: usize, trace: &mut Trace) {
        let n = trace.size;
        let gates = &mut trace.gates[t * 4 * n..][..4 * n];
        let (before, h) = trace.h.split_at_mut((t + 1) * n);
        self.memory.there.add_product(1, &before[t * n..], gates);
        let (before, c) = trace.c.split_at_mut((t + 1) * n);
        let before = &before[t * n..];
        let [input, forget, cell, output] = four(gates, n);
        for i in 0..n {
            input[i] = sigmoid(input[i]);
            forget[i] = sigmoid(forget[i]);
            cell[i] = cell[i].tanh();
            output[i] = sigmoid(output[i]);
            c[i] = forget[i] * before[i] + input[i] * cell[i];
            h[i] = output[i] * c[i].tanh();
        }
    }

    /// Before the way back: nothing comes after the last point.
    pub(crate) fn carry(&self) -> Carry {
        let zeros = vec![0.0; self.size()];
        Carry {
            h: zeros.clone(),
            c: zeros,
        }
    }

    /// Goes back through the whole line. `dh` is for its outputs. `None` when
    /// `stop` was set meanwhile.
    pub(crate) fn back(&self, dh: &[f32], trace: &mut Trace, stop: &AtomicBool) -> Option<()> {
        let mut carry = self.carry();
        for (t, dh) in dh.chunks_exact(self.size()).enumerate().rev() {
            go_on(stop)?;
            self.step_back(t, dh, trace, &mut carry);
        }
        Some(())
    }

    /// Takes the point `t` back. `dh` is for its output, without what came
    /// through the point after it, which is in `carry`.
    pub(crate) fn step_back(&self, t: usize, dh: &[f32], trace: &mut Trace, carry: &mut Carry) {
        let n = trace.size;
        let gates = &mut trace.gates[t * 4 * n..][..4 * n];
        let (before, c) = trace.c[t * n..][..2 * n].split_at(n);
        let [input, forget, cell, output] = four(gates, n);
        for i in 0..n {
            let shown = c[i].tanh();
            let dh = dh[i] + carry.h[i];
            let dc = dh * output[i] * (1.0 - shown * shown) + carry.c[i];
            carry.c[i] = dc * forget[i];
            let d_input = dc * cell[i] * input[i] * (1.0 - input[i]);
            cell[i] = dc * input[i] * (1.0 - cell[i] * cell[i]);
            input[i] = d_input;
            forget[i] = dc * before[i] * forget[i] * (1.0 - forget[i]);
            output[i] = dh * shown * output[i] * (1.0 - output[i]);
        }
        carry.h.fill(0.0);
        self.memory.back.add_product(1, gates, &mut carry.h);
    }

    /// Adds to `dx` what the inputs did to the loss, after the way back.
    pub(crate) fn inputs_back(&self, points: usize, trace: &Trace, dx: &mut [f32]) {
        self.input.back.add_product(points, &trace.gates, dx);
    }

    /// The same for the point `t` alone.
    pub(crate) fn input_back(&self, t: usize, trace: &Trace, dx: &mut [f32]) {
        let gates = &trace.gates[t * 4 * trace.size..][..4 * trace.size];
        self.input.back.add_product(1, gates, dx);
    }

    /// Adds the gradient of the cell, which got `x`, after the way back.
    pub(crate) fn learn(&self, points: usize, trace: &Trace, x: &[f32], g: &mut Weights) {
        self.input.learn(points, &trace.gates, x, g);
        let before = &trace.h[..points * trace.size];
        self.memory.learn(points, &trace.gates, before, g);
        for name in &self.bias_names {
            learn_bias(name, &trace.gates, g);
        }
    }
}
