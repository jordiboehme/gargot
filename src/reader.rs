//! The network that reads: it reads a try back, says how well the words can
//! be read, and where in the ink it read each letter.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::model::Model;
use crate::net::{Cell, Linear};
use crate::writer::Ink;

/// The usual limit: a try with a score below it can be read well, unless the
/// model has a limit of its own ([`Model::pass`]).
pub(crate) const PASS: f32 = 0.15;

/// How a try reads.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Reading {
    /// The CTC loss per letter: lower is better, infinite when the ink
    /// cannot hold the text at all.
    pub score: f32,
    /// For each letter, the point at which it was read. Empty when the
    /// score is infinite.
    pub at: Vec<usize>,
}

/// Reads each try: ink, and the text it should say (numbers of the
/// alphabet). A try reads the same whatever is read beside it. `None` when
/// `cancel` was set meanwhile.
pub(crate) fn read_many(
    m: &Model,
    tries: &[(&Ink, &[usize])],
    cancel: &AtomicBool,
) -> Option<Vec<Reading>> {
    let inks: Vec<&Ink> = tries.iter().map(|t| t.0).collect();
    let judge = |(log_probs, (_, text)): (Vec<Vec<f32>>, &(&Ink, &[usize]))| match (
        score(&log_probs, text),
        places(&log_probs, text),
    ) {
        (score, Some(at)) if score.is_finite() => Reading { score, at },
        _ => Reading {
            score: f32::INFINITY,
            at: Vec::new(),
        },
    };
    let all = log_probs(m, &inks, cancel)?;
    Some(all.into_iter().zip(tries).map(judge).collect())
}

/// Reads one try.
#[cfg(test)]
pub(crate) fn read(m: &Model, ink: &Ink, text: &[usize]) -> Reading {
    let all = read_many(m, &[(ink, text)], &AtomicBool::new(false));
    all.expect("nobody cancels").swap_remove(0)
}

/// How well `ink` reads as each of the `texts`; lower is better.
/// `None` when `cancel` was set meanwhile.
pub(crate) fn read_as(
    m: &Model,
    ink: &Ink,
    texts: &[Vec<usize>],
    cancel: &AtomicBool,
) -> Option<Vec<f32>> {
    let log_probs = log_probs(m, &[ink], cancel)?;
    Some(texts.iter().map(|t| score(&log_probs[0], t)).collect())
}

/// What the network gets of a try.
fn input(ink: &Ink) -> Vec<f32> {
    let step = |p: &crate::writer::InkPoint| [p.dx, p.dy, f32::from(u8::from(p.lift))];
    without_size(&ink.points.iter().map(step).collect::<Vec<_>>())
}

/// The `steps` (dx, dy, lift) without their size, one after the other.
pub(crate) fn without_size(steps: &[[f32; 3]]) -> Vec<f32> {
    divided(steps, deviations(steps))
}

/// How much the `steps` differ in x and in y. 1 when they do not.
pub(crate) fn deviations(steps: &[[f32; 3]]) -> [f32; 2] {
    [0, 1].map(|k: usize| {
        let n = steps.len().max(1) as f32;
        let mean = steps.iter().map(|s| s[k]).sum::<f32>() / n;
        let variance = steps.iter().map(|s| (s[k] - mean).powi(2)).sum::<f32>() / n;
        if variance == 0.0 {
            1.0
        } else {
            variance.sqrt()
        }
    })
}

/// The `steps` divided by a size in x and in y, one after the other.
pub(crate) fn divided(steps: &[[f32; 3]], [x, y]: [f32; 2]) -> Vec<f32> {
    let step = |s: &[f32; 3]| [s[0] / x, s[1] / y, s[2]];
    steps.iter().flat_map(step).collect()
}

/// For every point of each ink the log probability of each class: 0 is "no
/// letter here", then the letters of the alphabet. `None` when `cancel` was
/// set meanwhile.
pub(crate) fn log_probs(
    m: &Model,
    inks: &[&Ink],
    cancel: &AtomicBool,
) -> Option<Vec<Vec<Vec<f32>>>> {
    // The longest first: those that still go on are always the first rows.
    let mut order: Vec<usize> = (0..inks.len()).collect();
    order.sort_by_key(|i| std::cmp::Reverse(inks[*i].points.len()));
    let lengths: Vec<usize> = order.iter().map(|i| inks[*i].points.len()).collect();
    let mut values: Vec<Vec<f32>> = order.iter().map(|i| input(inks[*i])).collect();
    let mut wide = 3;
    for layer in 0..m.header().reader_layers {
        let cells = ["", "_reverse"]
            .map(|suffix| Cell::new(m, "reader.lstm", &format!("_l{layer}{suffix}")));
        let size = cells[0].size();
        let mut out: Vec<Vec<f32>> = lengths.iter().map(|n| vec![0.0; n * 2 * size]).collect();
        for (side, cell) in cells.iter().enumerate() {
            let mut state = cell.start(inks.len());
            for step in 0..lengths.first().copied().unwrap_or(0) {
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                let rows = lengths.partition_point(|n| *n > step);
                state.truncate(rows, size);
                // The second cell goes from the end of each ink to its start.
                let at = |row: usize| {
                    if side == 0 {
                        step
                    } else {
                        lengths[row] - 1 - step
                    }
                };
                let input: Vec<f32> = (0..rows)
                    .flat_map(|r| &values[r][at(r) * wide..][..wide])
                    .copied()
                    .collect();
                cell.step(rows, &input, &mut state);
                for (row, h) in state.h.chunks_exact(size).enumerate() {
                    let to = (at(row) * 2 + side) * size;
                    out[row][to..to + size].copy_from_slice(h);
                }
            }
        }
        (values, wide) = (out, 2 * size);
    }
    let last = Linear::new(m, "reader.fc");
    let mut found = vec![Vec::new(); inks.len()];
    for ((i, n), values) in order.iter().zip(&lengths).zip(&values) {
        let all = last.run(*n, values);
        let classes = m.alphabet().len() + 1;
        found[*i] = all
            .chunks_exact(classes)
            .map(|v| log_softmax(v.to_vec()))
            .collect();
    }
    Some(found)
}

pub(crate) fn log_softmax(mut v: Vec<f32>) -> Vec<f32> {
    let total = v.iter().copied().fold(f32::NEG_INFINITY, log_add);
    for x in &mut v {
        *x -= total;
    }
    v
}

/// `ln(exp(a) + exp(b))`.
pub(crate) fn log_add(a: f32, b: f32) -> f32 {
    let top = a.max(b);
    if top == f32::NEG_INFINITY {
        return top;
    }
    top + (a.min(b) - top).exp().ln_1p()
}

/// The classes a reading of `text` passes: a blank around every letter.
pub(crate) fn lattice(text: &[usize]) -> Vec<usize> {
    let letters = text.iter().flat_map(|c| [c + 1, 0]);
    std::iter::once(0).chain(letters).collect()
}

/// From which places before it a place of the lattice can be reached in one
/// point: itself, the one before, and past a blank between two different
/// letters.
pub(crate) fn sources(lattice: &[usize], i: usize) -> impl Iterator<Item = usize> {
    let skip = i >= 2 && lattice[i] != 0 && lattice[i] != lattice[i - 2];
    [Some(i), i.checked_sub(1), skip.then(|| i - 2)]
        .into_iter()
        .flatten()
}

/// The CTC loss of `text`, per letter.
pub(crate) fn score(log_probs: &[Vec<f32>], text: &[usize]) -> f32 {
    let never = AtomicBool::new(false);
    score_until(log_probs, text, &never).expect("nobody cancels")
}

/// The same, or `None` when `cancel` was set meanwhile. A long text at many
/// points takes a while.
pub(crate) fn score_until(
    log_probs: &[Vec<f32>],
    text: &[usize],
    cancel: &AtomicBool,
) -> Option<f32> {
    let lattice = lattice(text);
    let mut now = vec![f32::NEG_INFINITY; lattice.len()];
    for (t, p) in log_probs.iter().enumerate() {
        #[cfg(all(test, feature = "train"))]
        crate::train::testing::count_point(cancel);
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        now = (0..lattice.len())
            .map(|i| {
                let before = if t == 0 {
                    if i < 2 { 0.0 } else { f32::NEG_INFINITY }
                } else {
                    sources(&lattice, i)
                        .map(|j| now[j])
                        .fold(f32::NEG_INFINITY, log_add)
                };
                before + p[lattice[i]]
            })
            .collect();
    }
    let end = now.iter().rev().take(2).copied();
    let score = -end.fold(f32::NEG_INFINITY, log_add) / text.len().max(1) as f32;
    Some(if score.is_nan() { f32::INFINITY } else { score })
}

/// Where the most likely reading of `text` has each letter: the point at
/// which the letter is clearest. `None` when the ink cannot hold the text.
fn places(log_probs: &[Vec<f32>], text: &[usize]) -> Option<Vec<usize>> {
    let lattice = lattice(text);
    let mut best = vec![f32::NEG_INFINITY; lattice.len()];
    let mut came_from = Vec::with_capacity(log_probs.len());
    for (t, p) in log_probs.iter().enumerate() {
        let step: Vec<(f32, usize)> = (0..lattice.len())
            .map(|i| {
                let (before, from) = if t == 0 {
                    (if i < 2 { 0.0 } else { f32::NEG_INFINITY }, i)
                } else {
                    sources(&lattice, i)
                        .map(|j| (best[j], j))
                        .max_by(|a, b| a.0.total_cmp(&b.0))?
                };
                Some((before + p[lattice[i]], from))
            })
            .collect::<Option<_>>()?;
        best = step.iter().map(|s| s.0).collect();
        came_from.push(step.into_iter().map(|s| s.1).collect::<Vec<_>>());
    }
    let mut i = (0..lattice.len())
        .rev()
        .take(2)
        .max_by(|a, b| best[*a].total_cmp(&best[*b]))?;
    if !best[i].is_finite() {
        return None;
    }
    // Back through the reading: the clearest point of each letter.
    let mut at: Vec<Option<(f32, usize)>> = vec![None; text.len()];
    for t in (0..log_probs.len()).rev() {
        if i % 2 == 1 {
            let clear = log_probs[t][lattice[i]];
            let place = &mut at[i / 2];
            if place.is_none_or(|(most, _)| clear > most) {
                *place = Some((clear, t));
            }
        }
        i = came_from[t][i];
    }
    at.into_iter().map(|p| p.map(|(_, t)| t)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{real_model, tiny, tiny_reference};
    use crate::writer::{InkPoint, write};

    fn ink(steps: &[[f32; 3]]) -> Ink {
        let point = |s: &[f32; 3]| InkPoint {
            dx: s[0],
            dy: s[1],
            lift: s[2] > 0.5,
            letter: 0,
        };
        Ink {
            points: steps.iter().map(point).collect(),
        }
    }

    #[test]
    fn the_tiny_reader_matches_pytorch() {
        let (m, r) = (tiny(), tiny_reference());
        let ink = ink(&r.steps);
        let found = log_probs(&m, &[&ink], &AtomicBool::new(false))
            .unwrap()
            .swap_remove(0);
        assert_eq!(found.len(), r.log_probs.len());
        for (a, b) in found.iter().flatten().zip(r.log_probs.iter().flatten()) {
            assert!((a - b).abs() < 1e-4, "{a} {b}");
        }
        let score = read(&m, &ink, &r.text).score;
        assert!((score - r.score).abs() < 1e-4, "{score} {}", r.score);
    }

    #[test]
    fn side_by_side_reads_the_same() {
        let (m, r) = (tiny(), tiny_reference());
        // Not in the order of their lengths, and one without any ink.
        let inks = [20, 50, 0, 3, 50].map(|n| ink(&r.steps[50 - n..]));
        let texts: [&[usize]; 5] = [&[1, 2], &r.text, &[1], &[2], &[3, 3]];
        let tries: Vec<_> = inks.iter().zip(texts).collect();
        let together = read_many(&m, &tries, &AtomicBool::new(false)).unwrap();
        assert_eq!(together.len(), 5);
        for ((ink, text), found) in tries.iter().zip(&together) {
            assert_eq!(*found, read(&m, ink, text), "{text:?}");
        }
        assert!(together[1].score.is_finite());
    }

    #[test]
    fn cancel_stops_the_reading() {
        let (m, r) = (tiny(), tiny_reference());
        let ink = ink(&r.steps);
        let set = AtomicBool::new(true);
        assert_eq!(read_many(&m, &[(&ink, &r.text)], &set), None);
        assert_eq!(read_as(&m, &ink, &[vec![1]], &set), None);
    }

    #[test]
    fn letters_are_read_in_order() {
        let (m, r) = (tiny(), tiny_reference());
        for text in [&r.text[..], &[1, 1, 1], &[2]] {
            let at = read(&m, &ink(&r.steps), text).at;
            assert_eq!(at.len(), text.len());
            assert!(at.windows(2).all(|w| w[0] < w[1]), "{at:?}");
            assert!(at.iter().all(|i| *i < r.steps.len()));
        }
    }

    #[test]
    fn too_little_ink_never_passes() {
        let (m, r) = (tiny(), tiny_reference());
        for n in 0..3 {
            let found = read(&m, &ink(&r.steps[..n]), &r.text);
            assert_eq!(found.score, f32::INFINITY, "{n}");
            assert!(found.at.is_empty(), "{n}");
        }
        // Twins need a gap between them: 3 points are not enough for "aab".
        assert_eq!(
            read(&m, &ink(&r.steps[..3]), &[1, 1, 2]).score,
            f32::INFINITY
        );
    }

    #[test]
    fn broken_ink_never_passes() {
        let (m, r) = (tiny(), tiny_reference());
        let mut steps = r.steps.clone();
        steps[7][0] = f32::NAN;
        let found = read(&m, &ink(&steps), &r.text);
        assert_eq!((found.score, found.at.len()), (f32::INFINITY, 0));
    }

    #[test]
    #[ignore = "needs the real model"]
    fn wrong_words_score_worse() {
        let (m, _) = real_model();
        let text = |s: &str| -> Vec<usize> {
            let number = |c| m.alphabet().iter().position(|a| *a == c).unwrap();
            s.chars().map(number).collect()
        };
        let right = text("Hello from Rust");
        let ink = (0..64)
            .map(|seed| write(&m, &right, 1.3, seed))
            .find(|ink| read(&m, ink, &right).score < PASS)
            .expect("one of 64 tries passes");
        let wrong = read(&m, &ink, &text("Jelly farm Dust")).score;
        assert!(wrong > 5.0 * PASS, "{wrong}");
    }
}
