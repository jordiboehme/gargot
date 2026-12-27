//! The numbers of one network by name: its weights, or a gradient for them.

use std::collections::BTreeMap;

use super::sample::Line;
use crate::model::{Model, ModelError, Tensor};
use crate::rounds::in_parallel;

/// All tensors of one network, by the names [`Header::needed`] gives them.
///
/// [`Header::needed`]: crate::model::Header::needed
#[derive(Debug, Clone)]
pub(crate) struct Weights(pub BTreeMap<String, Tensor>);

impl Weights {
    /// The weights of the `network` "writer" or "reader" of `m`.
    pub(crate) fn of(m: &Model, network: &str) -> Weights {
        let needed = m.header().needed().expect("the header was checked");
        let own = needed
            .into_iter()
            .filter(|(name, _, _)| name.split('.').next() == Some(network));
        let tensor = |(name, rows, cols): (String, usize, usize)| {
            let data = m.numbers(&name);
            (name, Tensor { rows, cols, data })
        };
        Weights(own.map(tensor).collect())
    }

    /// The same tensors, full of zeros.
    pub(crate) fn zeros_like(&self) -> Weights {
        let zeros = |(name, t): (&String, &Tensor)| {
            let data = vec![0.0; t.data.len()];
            (name.clone(), Tensor { data, ..*t })
        };
        Weights(self.0.iter().map(zeros).collect())
    }

    /// `m` with these weights in place of its own. An error when a number is
    /// not finite.
    pub(crate) fn put_into(&self, m: &Model) -> Result<Model, ModelError> {
        Model::assemble(m.header().clone(), |name, _, _| {
            let own = self.0.get(name).map(|t| t.data.clone());
            Ok(own.unwrap_or_else(|| m.numbers(name)))
        })
    }

    pub(crate) fn get(&self, name: &str) -> &Tensor {
        &self.0[name]
    }

    pub(crate) fn get_mut(&mut self, name: &str) -> &mut Tensor {
        self.0.get_mut(name).expect("every network has its tensors")
    }

    /// Panics when `other` does not have the same tensors: they are paired by
    /// their order.
    pub(crate) fn assert_same_tensors(&self, other: &Weights) {
        let sizes = |w: &Weights| -> Vec<(String, usize)> {
            let size = |(name, t): (&String, &Tensor)| (name.clone(), t.data.len());
            w.0.iter().map(size).collect()
        };
        assert_eq!(sizes(self), sizes(other), "these are other tensors");
    }

    /// Moves by a `share` of the way to `other`, which must have the same
    /// tensors. With a share of 1 these are exactly the `other` ones.
    pub(crate) fn follow(&mut self, other: &Weights, share: f32) {
        self.assert_same_tensors(other);
        if share >= 1.0 {
            self.clone_from(other);
            return;
        }
        for (a, b) in self.0.values_mut().zip(other.0.values()) {
            for (a, b) in a.data.iter_mut().zip(&b.data) {
                *a += share * (b - *a);
            }
        }
    }

    /// Adds the numbers of `other`, which must have the same tensors.
    pub(crate) fn add(&mut self, other: &Weights) {
        self.assert_same_tensors(other);
        for (a, b) in self.0.values_mut().zip(other.0.values()) {
            for (a, b) in a.data.iter_mut().zip(&b.data) {
                *a += b;
            }
        }
    }
}

/// What `one` gives for each line, in order. With a gradient `g`, `one` also
/// gets one to add its own to. Each thread has a gradient for itself, and
/// always the same lines, so the same number of threads gives the same sums.
/// `None` when `one` gives it for a line, as it was stopped; then `g` is as
/// before.
pub(crate) fn share_lines<T: Send>(
    lines: &[&Line],
    threads: usize,
    g: Option<&mut Weights>,
    one: &(impl Fn(&Line, Option<&mut Weights>) -> Option<T> + Sync),
) -> Option<Vec<T>> {
    let groups = groups(lines, threads);
    let zeros = g.as_ref().map(|g| g.zeros_like());
    let run = |group: usize| {
        let mut own = zeros.clone();
        let of = |i: &usize| Some((*i, one(lines[*i], own.as_mut())?));
        let found: Vec<(usize, T)> = groups[group].iter().map(of).collect::<Option<_>>()?;
        Some((found, own))
    };
    let all: Option<Vec<_>> = in_parallel(0..groups.len(), groups.len(), &run)
        .into_iter()
        .collect();
    let (found, gradients): (Vec<_>, Vec<_>) = all?.into_iter().unzip();
    if let Some(g) = g {
        for own in gradients.iter().flatten() {
            g.add(own);
        }
    }
    let mut found: Vec<(usize, T)> = found.into_iter().flatten().collect();
    found.sort_by_key(|f| f.0);
    Some(found.into_iter().map(|f| f.1).collect())
}

/// The numbers of the lines for each thread, with about as many points for
/// each: the longest line first, always to the thread with the fewest.
fn groups(lines: &[&Line], threads: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by_key(|i| std::cmp::Reverse(lines[*i].steps.len()));
    let mut groups = vec![(0, Vec::new()); threads.clamp(1, lines.len().max(1))];
    for i in order {
        let least = groups.iter_mut().min_by_key(|(points, _)| *points);
        let (points, group) = least.expect("there is a thread");
        *points += lines[i].steps.len();
        group.push(i);
    }
    groups.into_iter().map(|(_, group)| group).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::tiny;
    use crate::train::testing::wavy_line;
    use crate::writer::write;

    #[test]
    fn unchanged_weights_write_the_same() {
        let m = tiny();
        for network in ["writer", "reader"] {
            let again = Weights::of(&m, network).put_into(&m).unwrap();
            assert_eq!(again.to_bytes(), m.to_bytes(), "{network}");
            let text = [1, 2, 0, 3];
            assert_eq!(write(&again, &text, 1.0, 5), write(&m, &text, 1.0, 5));
        }
    }

    #[test]
    fn changed_weights_change_only_their_network() {
        let m = tiny();
        let mut w = Weights::of(&m, "writer");
        w.get_mut("writer.output_layer.bias").data[0] = 9.0;
        let changed = w.put_into(&m).unwrap();
        assert_eq!(changed.bias("writer.output_layer.bias")[0], 9.0);
        let numbers = |m: &Model| m.numbers("reader.fc.weight");
        assert_eq!(numbers(&changed), numbers(&m));
        w.get_mut("writer.output_layer.bias").data[0] = f32::NAN;
        assert!(w.put_into(&m).is_err());
    }

    #[test]
    fn lines_are_shared_by_their_points() {
        let lines = [10, 80, 30, 40, 0].map(|points| wavy_line(5, points, 1));
        let lines: Vec<&Line> = lines.iter().collect();
        assert_eq!(groups(&lines, 2), [vec![1, 4], vec![3, 2, 0]]);
        assert_eq!(groups(&lines, 0).len(), 1);
        assert_eq!(groups(&lines, 99).len(), 5);
        assert_eq!(groups(&[], 4), [Vec::<usize>::new()]);
        let points = |line: &Line, _: Option<&mut Weights>| Some(line.steps.len());
        let found = share_lines(&lines, 3, None, &points).unwrap();
        assert_eq!(found, [10, 80, 30, 40, 0]);
    }

    #[test]
    fn a_stopped_line_leaves_the_gradient_as_it_was() {
        let lines = [10, 80, 30].map(|points| wavy_line(5, points, 1));
        let lines: Vec<&Line> = lines.iter().collect();
        let name = "writer.output_layer.bias";
        let mut g = Weights::of(&tiny(), "writer").zeros_like();
        let mut go = |stopped: usize| {
            let one = |line: &Line, g: Option<&mut Weights>| {
                g.unwrap().get_mut(name).data[0] += 1.0;
                (line.steps.len() != stopped).then_some(())
            };
            let found = share_lines(&lines, 2, Some(&mut g), &one);
            (found.is_some(), g.get(name).data[0])
        };
        assert_eq!(go(30), (false, 0.0));
        assert_eq!(go(0), (true, 3.0));
    }

    #[test]
    fn weights_follow_others_by_a_share_of_the_way() {
        let name = "writer.output_layer.bias";
        let mut average = Weights::of(&tiny(), "writer").zeros_like();
        let mut now = average.clone();
        let mut found = Vec::new();
        for v in [8.0, 8.0, -4.0] {
            now.get_mut(name).data[1] = v;
            average.follow(&now, 0.25);
            found.push(average.get(name).data[1]);
        }
        // 0 + (8 - 0) / 4, 2 + (8 - 2) / 4, 3.5 + (-4 - 3.5) / 4
        assert_eq!(found, [2.0, 3.5, 1.625]);
        assert_eq!(average.get(name).data[0], 0.0);
        // All of the way is exact, also where a difference would be rounded.
        average.get_mut(name).data[1] = 1e9;
        now.get_mut(name).data[1] = 0.1;
        average.follow(&now, 1.0);
        assert_eq!(average.get(name).data[1], 0.1);
    }

    #[test]
    #[should_panic(expected = "other tensors")]
    fn a_gradient_of_the_other_network_is_refused() {
        let [mut a, b] = ["writer", "reader"].map(|n| Weights::of(&tiny(), n));
        a.add(&b);
    }

    #[test]
    #[should_panic(expected = "other tensors")]
    fn a_tensor_of_another_length_is_refused() {
        let mut a = Weights::of(&tiny(), "writer");
        let mut b = a.zeros_like();
        b.get_mut("writer.output_layer.bias").data.pop();
        a.add(&b);
    }
}
