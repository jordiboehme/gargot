//! Adam: how far each weight goes after a gradient.

use super::weights::Weights;

/// The usual values, which PyTorch takes too: how much of the old means
/// stays, and what keeps the division away from zero.
const STAYS: [f64; 2] = [0.9, 0.999];
const TINY: f32 = 1e-8;

/// What Adam remembers between two steps.
pub(crate) struct Adam {
    steps: i32,
    /// The running means of the gradient and of its square.
    mean: Weights,
    square: Weights,
}

impl Adam {
    pub(crate) fn new(w: &Weights) -> Adam {
        Adam {
            steps: 0,
            mean: w.zeros_like(),
            square: w.zeros_like(),
        }
    }

    /// Moves `w` against the gradient `g`, which is made shorter when its
    /// length is above `limit`. A gradient that is not finite changes nothing
    /// at all; then this is false. `w` and `g` must have the tensors `new` got.
    pub(crate) fn step(&mut self, w: &mut Weights, g: &Weights, rate: f32, limit: f32) -> bool {
        w.assert_same_tensors(&self.mean);
        w.assert_same_tensors(g);
        let numbers = g.0.values().flat_map(|t| &t.data);
        let length = numbers.map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        if !length.is_finite() {
            return false;
        }
        // PyTorch adds the same small number to the length.
        let shorter = (f64::from(limit) / (length + 1e-6)).min(1.0) as f32;
        self.steps += 1;
        // The means start at zero, so they are too small at first.
        let [mean_part, square_part] = STAYS.map(|stays| 1.0 - stays.powi(self.steps));
        let rate = (f64::from(rate) / mean_part) as f32;
        let grow = (1.0 / square_part.sqrt()) as f32;
        let stays = STAYS.map(|v| v as f32);
        let new = STAYS.map(|v| (1.0 - v) as f32);
        let means = self.mean.0.values_mut().zip(self.square.0.values_mut());
        for ((w, g), (mean, square)) in w.0.values_mut().zip(g.0.values()).zip(means) {
            let means = mean.data.iter_mut().zip(&mut square.data);
            for ((w, g), (mean, square)) in w.data.iter_mut().zip(&g.data).zip(means) {
                let g = g * shorter;
                *mean = stays[0] * *mean + new[0] * g;
                *square = stays[1] * *square + new[1] * g * g;
                *w -= rate * *mean / (square.sqrt() * grow + TINY);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::model::Tensor;
    use crate::train::testing::tiny_training;

    fn weights(numbers: &[Vec<f32>]) -> Weights {
        let tensor = |(i, data): (usize, &Vec<f32>)| {
            let (rows, cols) = (4, data.len() / 4);
            let data = data.clone();
            (i.to_string(), Tensor { rows, cols, data })
        };
        Weights(
            numbers
                .iter()
                .enumerate()
                .map(tensor)
                .collect::<BTreeMap<_, _>>(),
        )
    }

    #[test]
    fn adam_matches_pytorch() {
        let r = tiny_training().adam;
        let mut w = weights(&r.start);
        let mut adam = Adam::new(&w);
        assert_eq!(r.steps.len(), 3);
        for (i, step) in r.steps.iter().enumerate() {
            assert!(adam.step(&mut w, &weights(&step.gradient), r.rate, r.limit));
            for (found, expected) in w.0.values().zip(&step.after) {
                for (a, b) in found.data.iter().zip(expected) {
                    assert!((a - b).abs() < 1e-6, "step {i}: {a} {b}");
                }
            }
        }
    }

    #[test]
    fn a_gradient_that_is_not_finite_is_left_out() {
        let r = tiny_training().adam;
        let good = |i: usize| weights(&r.steps[i].gradient);
        let run = |bad: Option<f32>| {
            let mut w = weights(&r.start);
            let mut adam = Adam::new(&w);
            assert!(adam.step(&mut w, &good(0), r.rate, r.limit));
            if let Some(bad) = bad {
                let mut g = good(1);
                g.get_mut("1").data[2] = bad;
                assert!(!adam.step(&mut w, &g, r.rate, r.limit));
            }
            assert!(adam.step(&mut w, &good(2), r.rate, r.limit));
            w.get("0").data.clone()
        };
        let expected = run(None);
        for bad in [f32::NAN, f32::INFINITY] {
            assert_eq!(run(Some(bad)), expected);
        }
    }

    #[test]
    #[should_panic(expected = "other tensors")]
    fn a_gradient_for_other_tensors_is_refused() {
        let r = tiny_training().adam;
        let mut w = weights(&r.start);
        let g = weights(&r.steps[0].gradient[..1]);
        Adam::new(&w).step(&mut w, &g, r.rate, r.limit);
    }

    #[test]
    #[should_panic(expected = "other tensors")]
    fn weights_of_another_network_are_refused() {
        let r = tiny_training().adam;
        let mut w = weights(&r.start[..1]);
        let g = weights(&r.steps[0].gradient[..1]);
        Adam::new(&weights(&r.start)).step(&mut w, &g, r.rate, r.limit);
    }
}
