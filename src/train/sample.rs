//! One line of a person's writing, made ready to learn from.

use std::collections::HashSet;

use crate::letters::clean;
use crate::model::Model;

/// Thinned ink has about this many points for each letter.
const POINTS_PER_LETTER: usize = 25;
/// The fewest letters a sample has.
const FEWEST_LETTERS: usize = 4;
/// The most points a sample has after thinning.
const MOST_POINTS: usize = 2600;

/// A line jumps when its steps are more than so many times as large as those of
/// the line in the middle. People mix writing of very different sizes, and a
/// pen that goes back from the end of a long line for a dot makes its steps
/// several times larger, too. A point that is wrong makes them hundreds of
/// times larger.
const JUMP: f64 = 20.0;

/// One line that a person wrote by hand, and what it says. Printed with
/// `{:?}` it only tells how much there is, as both are private.
#[derive(Clone, PartialEq)]
#[non_exhaustive]
pub struct Sample {
    /// What was written.
    pub text: String,
    /// The pen strokes as x, y in any unit, y goes down, in the order they
    /// were written. All samples of one call must have the same unit. The
    /// writing should have about the same size, too. A few large headings do
    /// no harm. When many lines are three times larger than the others, scale
    /// them down first, or small lines can be left out.
    pub strokes: Vec<Vec<[f64; 2]>>,
    /// Whether the text is known to be right: a person confirmed it, or
    /// copied it from a practice page. Such a line is learned from even when
    /// the reader is not sure or likes another text better. Only ink that
    /// cannot hold the text is still dropped, and strokes that jump are
    /// skipped, see [`Skip::Jumps`].
    pub checked: bool,
}

impl Sample {
    /// A line with its text and its pen strokes, see the fields. The text does
    /// not count as [checked](Self::checked).
    pub fn new(text: impl Into<String>, strokes: Vec<Vec<[f64; 2]>>) -> Sample {
        Sample {
            text: text.into(),
            strokes,
            checked: false,
        }
    }

    /// Sets whether the text is known to be right.
    #[must_use]
    pub fn checked(mut self, checked: bool) -> Self {
        self.checked = checked;
        self
    }
}

impl std::fmt::Debug for Sample {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sample")
            .field("letters", &self.text.chars().count())
            .field("strokes", &self.strokes.len())
            .field("points", &self.strokes.iter().map(Vec::len).sum::<usize>())
            .field("checked", &self.checked)
            .finish()
    }
}

/// Why a sample cannot be learned from.
#[derive(Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Skip {
    /// The model does not know these letters, each once. The message shows them,
    /// and they are from the text: do not log it when the texts are private.
    /// `{:?}` leaves them out.
    #[error("the model does not know these letters: {0}")]
    UnknownLetters(String),
    /// The text has fewer than 4 letters.
    #[error("the text has fewer than {FEWEST_LETTERS} letters")]
    TooShort,
    /// There are no strokes, all points are on one spot, or a number is not
    /// finite or far too large.
    #[error("there is no ink to learn from")]
    NoInk,
    /// The ink still has more than 2600 points after thinning.
    #[error("the ink has more than {MOST_POINTS} points")]
    TooLong,
    /// Some points are far away from the others: the steps of the pen are more
    /// than 20 times as large as in most of the samples. Most often one point
    /// is wrong. This is also so when the sample is [checked](Sample::checked).
    #[error("the strokes jump much farther than those of the other samples")]
    Jumps,
}

/// Without the letters, unlike the message.
impl std::fmt::Debug for Skip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Skip::UnknownLetters(_) => "UnknownLetters(..)",
            Skip::TooShort => "TooShort",
            Skip::NoInk => "NoInk",
            Skip::TooLong => "TooLong",
            Skip::Jumps => "Jumps",
        })
    }
}

/// A sample as the networks take it.
#[derive(Debug, PartialEq)]
pub(crate) struct Prepared {
    /// The numbers of the letters in the model's alphabet.
    pub text: Vec<usize>,
    /// Step x and step y from the point before, in the unit of the sample,
    /// and 1.0 for the lift when the pen lifts after the point. The first
    /// step is 0, 0.
    pub points: Vec<[f32; 3]>,
    /// As in the sample.
    pub checked: bool,
    /// Where it is among the samples: one place, and more for copies.
    pub places: Vec<usize>,
}

/// Prepares all `samples` for the model `m`, in their order. Lines whose steps
/// are far too large are skipped: a single one would spoil the [`Scale`] of all.
pub(crate) fn prepare_all(m: &Model, samples: &[Sample]) -> Vec<Result<Prepared, Skip>> {
    let mut all: Vec<_> = samples.iter().map(|s| prepare(m, s)).collect();
    let sizes: Vec<[f64; 2]> = all.iter().flatten().map(size).collect();
    let most = largest(&sizes);
    for (i, line) in all.iter_mut().enumerate() {
        let jumps = |line: &Prepared| {
            let size = size(line);
            size[0] > most[0] || size[1] > most[1]
        };
        if line.as_ref().is_ok_and(jumps) {
            *line = Err(Skip::Jumps);
        }
        if let Ok(line) = line {
            line.places = vec![i];
        }
    }
    all
}

/// How large the steps x and y of a line are: the root of the mean of their
/// squares, so both their mean and their deviation make it larger.
fn size(line: &Prepared) -> [f64; 2] {
    let count = line.points.len().max(1) as f64;
    [0, 1].map(|k| {
        let squares = line.points.iter().map(|p| f64::from(p[k]).powi(2));
        (squares.sum::<f64>() / count).sqrt()
    })
}

/// The largest size x and y of a line that does not jump. It comes from the
/// line in the middle, which a few wrong lines hardly change.
fn largest(sizes: &[[f64; 2]]) -> [f64; 2] {
    let middle = [0, 1].map(|k| {
        let mut all: Vec<f64> = sizes.iter().map(|size| size[k]).collect();
        all.sort_by(f64::total_cmp);
        // Of two in the middle the smaller one: too large is what is wrong.
        let place = all.len().saturating_sub(1) / 2;
        all.get(place).copied().unwrap_or(0.0)
    });
    // Most lines are flat: then the other axis says what is usual.
    [0, 1].map(|k| match middle[k] {
        0.0 if middle[1 - k] > 0.0 => JUMP * middle[1 - k],
        0.0 => f64::INFINITY,
        size => JUMP * size,
    })
}

/// Cleans the text and thins the ink of `s` for the model `m`.
pub(crate) fn prepare(m: &Model, s: &Sample) -> Result<Prepared, Skip> {
    let line = clean(&s.text);
    let text = numbers(m, &line)?;
    let letters = line.chars().filter(|c| *c != ' ').count();
    if letters < FEWEST_LETTERS {
        return Err(Skip::TooShort);
    }
    // Before thinning, which could drop the bad number.
    if !s.strokes.iter().flatten().flatten().all(|v| v.is_finite()) {
        return Err(Skip::NoInk);
    }
    let points = steps(&s.strokes, letters * POINTS_PER_LETTER);
    let finite = points.as_flattened().iter().all(|v| v.is_finite());
    let moves = points.iter().any(|p| p[0] != 0.0 || p[1] != 0.0);
    if !finite || !moves {
        return Err(Skip::NoInk);
    }
    if points.len() > MOST_POINTS {
        return Err(Skip::TooLong);
    }
    Ok(Prepared {
        text,
        points,
        checked: s.checked,
        places: Vec::new(),
    })
}

/// The number of each letter of `line` in the alphabet of `m`.
fn numbers(m: &Model, line: &str) -> Result<Vec<usize>, Skip> {
    let mut numbers = Vec::new();
    let mut unknown = String::new();
    let mut seen = HashSet::new();
    for c in line.chars() {
        match m.alphabet().iter().position(|a| *a == c) {
            Some(number) => numbers.push(number),
            None if seen.insert(c) => unknown.push(c),
            None => {}
        }
    }
    if unknown.is_empty() {
        Ok(numbers)
    } else {
        Err(Skip::UnknownLetters(unknown))
    }
}

/// The pen steps of `strokes`, thinned to about `wanted` points. Points are
/// dropped by their count, never by their distance, so places that were
/// written slowly stay dense. The ends of each stroke always stay.
fn steps(strokes: &[Vec<[f64; 2]>], wanted: usize) -> Vec<[f32; 3]> {
    let total: usize = strokes.iter().map(Vec::len).sum();
    let mut out = Vec::new();
    let mut before = None;
    let mut at = 0;
    for stroke in strokes {
        for (i, point) in stroke.iter().enumerate() {
            let last = i + 1 == stroke.len();
            // True for `wanted` of `total` points, evenly spread, and for
            // all of them when there are no more than `wanted`.
            if i == 0 || last || at * wanted % total < wanted {
                let [x, y] = before.unwrap_or(*point);
                let lift = if last { 1.0 } else { 0.0 };
                // Subtracted in f64: page positions can be huge.
                out.push([(point[0] - x) as f32, (point[1] - y) as f32, lift]);
                before = Some(*point);
            }
            at += 1;
        }
    }
    out
}

/// A line on the scale of the networks, ready for a learning step.
#[derive(Debug, Clone)]
pub(crate) struct Line {
    /// The numbers of the letters in the model's alphabet.
    pub text: Vec<usize>,
    /// The points of [`Scale::normal`].
    pub steps: Vec<[f32; 3]>,
}

impl Line {
    pub(crate) fn new(scale: &Scale, line: &Prepared) -> Line {
        Line {
            text: line.text.clone(),
            steps: scale.normal(line),
        }
    }
}

/// Mean and standard deviation of the pen steps x and y. With them the unit
/// the strokes were measured in does not matter.
pub(crate) struct Scale {
    pub mean: [f32; 2],
    pub std: [f32; 2],
}

impl Scale {
    /// The scale of all steps of `lines`. A deviation of zero counts as one,
    /// so that nothing is divided by zero.
    pub(crate) fn of(lines: &[&Prepared]) -> Scale {
        let points = || lines.iter().flat_map(|line| &line.points);
        let count = points().count().max(1) as f64;
        let mean = [0, 1].map(|k| points().map(|p| f64::from(p[k])).sum::<f64>() / count);
        let std = [0, 1].map(|k| {
            let square = |p: &[f32; 3]| (f64::from(p[k]) - mean[k]).powi(2);
            let std = (points().map(square).sum::<f64>() / count).sqrt() as f32;
            if std > 0.0 { std } else { 1.0 }
        });
        Scale {
            mean: mean.map(|v| v as f32),
            std,
        }
    }

    /// The points of `line` with steps in deviations from the mean.
    pub(crate) fn normal(&self, line: &Prepared) -> Vec<[f32; 3]> {
        let one = |v: f32, k: usize| (v - self.mean[k]) / self.std[k];
        let point = |p: &[f32; 3]| [one(p[0], 0), one(p[1], 1), p[2]];
        line.points.iter().map(point).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::tiny;

    fn sample(text: &str, strokes: Vec<Vec<[f64; 2]>>) -> Sample {
        Sample {
            text: text.into(),
            strokes,
            checked: false,
        }
    }

    /// A wavy stroke of `points` points, from x = `from` on.
    fn wave(from: usize, points: usize) -> Vec<[f64; 2]> {
        let at = |i: usize| [i as f64, (i % 7) as f64];
        (from..from + points).map(at).collect()
    }

    /// Where the points are, seen from the first one.
    fn positions(line: &Prepared) -> Vec<[f32; 2]> {
        let mut at = [0.0, 0.0];
        let go = |p: &[f32; 3]| {
            at = [at[0] + p[0], at[1] + p[1]];
            at
        };
        line.points.iter().map(go).collect()
    }

    #[test]
    fn the_text_is_cleaned_and_numbered() {
        let s = sample("  ab\u{a0} ca.\u{ad} ", vec![wave(0, 10)]);
        let line = prepare(&tiny(), &s).unwrap();
        // The alphabet of the tiny model is " abc.".
        assert_eq!(line.text, [1, 2, 0, 3, 1, 4]);
    }

    #[test]
    fn steps_go_across_strokes_and_lifts_end_them() {
        // Page positions far too large for f32 to tell the points apart.
        let far = 1e12;
        let strokes = vec![
            vec![[far, far], [far + 1.0, far + 2.0]],
            vec![[far + 4.0, far - 1.0]],
        ];
        let line = prepare(&tiny(), &sample("abca", strokes)).unwrap();
        let expected = [[0.0, 0.0, 0.0], [1.0, 2.0, 1.0], [3.0, -3.0, 1.0]];
        assert_eq!(line.points, expected);
    }

    #[test]
    fn ink_is_thinned_in_time() {
        let s = sample("abca", vec![wave(0, 200), wave(200, 200)]);
        let line = prepare(&tiny(), &s).unwrap();
        assert!(
            line.points.len().abs_diff(100) <= 4,
            "{}",
            line.points.len()
        );
        let lifts: Vec<usize> = (0..line.points.len())
            .filter(|i| line.points[*i][2] == 1.0)
            .collect();
        assert_eq!(lifts.len(), 2);
        assert_eq!(lifts[1], line.points.len() - 1);
        let at = positions(&line);
        let raw = |i: usize| [i as f32, (i % 7) as f32];
        assert_eq!(at[0], raw(0));
        assert_eq!(at[lifts[0]], raw(199));
        assert_eq!(at[lifts[0] + 1], raw(200));
        assert_eq!(at[lifts[1]], raw(399));
    }

    /// 45 strokes of 4 points, 180 for the 100 that are wanted. The ends stay,
    /// and as many of the middle points as if it were one long stroke.
    #[test]
    fn many_strokes_are_thinned_together() {
        let strokes: Vec<_> = (0..45).map(|i| wave(4 * i, 4)).collect();
        let line = prepare(&tiny(), &sample("abca", strokes.clone())).unwrap();
        let middle = line.points.len() - 2 * 45;
        assert!(middle.abs_diff(2 * 45 * 100 / 180) <= 1, "{middle}");

        let at = positions(&line);
        let ends = line.points.iter().map(|p| p[2] == 1.0);
        let points: Vec<_> = at.iter().map(|p| p.map(f64::from)).zip(ends).collect();
        let found: Vec<_> = points.split_inclusive(|(_, end)| *end).collect();
        assert_eq!(found.len(), 45);
        for (found, stroke) in found.iter().zip(&strokes) {
            assert_eq!(
                (found[0].0, found[found.len() - 1].0),
                (stroke[0], stroke[3])
            );
        }
    }

    #[test]
    fn slow_places_stay_dense() {
        // 100 points close together, then 100 points far apart.
        let x = |i: usize| if i < 100 { i } else { 100 + (i - 100) * 10 };
        let stroke = (0..200).map(|i| [x(i) as f64, 0.0]).collect();
        let line = prepare(&tiny(), &sample("abca", vec![stroke])).unwrap();
        let count = |step: f32| line.points.iter().filter(|p| p[0] == step).count();
        assert!(count(2.0) >= 48, "{}", count(2.0));
        assert!(count(20.0) >= 48, "{}", count(20.0));
    }

    #[test]
    fn spaces_get_no_points() {
        let line = prepare(&tiny(), &sample("a b c a", vec![wave(0, 400)])).unwrap();
        assert!(
            line.points.len().abs_diff(100) <= 2,
            "{}",
            line.points.len()
        );
    }

    #[test]
    fn strange_strokes_are_skipped() {
        let go = |strokes| prepare(&tiny(), &sample("abca", strokes));
        let line = go(vec![vec![], wave(0, 3), vec![], vec![[9.0, 9.0]]]).unwrap();
        assert_eq!(line.points.len(), 4);
        assert_eq!(line.points[2][2], 1.0);
        assert_eq!(line.points[3], [7.0, 7.0, 1.0]);
        for bad in [f64::NAN, f64::INFINITY] {
            let mut stroke = wave(0, 400);
            // A point that thinning would drop.
            stroke[1][1] = bad;
            assert_eq!(go(vec![stroke]).unwrap_err(), Skip::NoInk);
        }
        // Finite, but the step is too long for the network's numbers.
        let apart = vec![vec![[0.0, 0.0], [1e300, 0.0]]];
        assert_eq!(go(apart).unwrap_err(), Skip::NoInk);
        let one_spot = vec![vec![[5.0, 5.0]; 3], vec![[5.0, 5.0]]];
        assert_eq!(go(one_spot).unwrap_err(), Skip::NoInk);
        assert_eq!(go(vec![]).unwrap_err(), Skip::NoInk);
        assert_eq!(go(vec![vec![]]).unwrap_err(), Skip::NoInk);
    }

    #[test]
    fn a_text_of_fewer_than_four_letters_is_too_short() {
        let go = |text| prepare(&tiny(), &sample(text, vec![wave(0, 10)]));
        assert_eq!(go("a b c ").unwrap_err(), Skip::TooShort);
        assert_eq!(go("").unwrap_err(), Skip::TooShort);
        assert!(go("abca").is_ok());
    }

    #[test]
    fn more_than_2600_points_are_too_long() {
        // Every dot is the start of a stroke, so thinning keeps it.
        let go = |dots: usize| {
            let strokes = (0..dots).map(|i| vec![[i as f64, 0.0]]).collect();
            prepare(&tiny(), &sample("abca", strokes))
        };
        assert_eq!(go(2600).unwrap().points.len(), 2600);
        assert_eq!(go(2601).unwrap_err(), Skip::TooLong);
    }

    #[test]
    fn a_sample_is_made_step_by_step() {
        let made = Sample::new("abca", vec![wave(0, 10)]);
        assert_eq!(made, sample("abca", vec![wave(0, 10)]));
        let checked = made.clone().checked(true);
        assert!(checked.checked && checked != made);
        assert_eq!(checked.checked(false), made);
    }

    /// It can end up in a log.
    #[test]
    fn nothing_private_is_printed() {
        let s = sample("zebra ü", vec![vec![[12.5, 34.5]; 3], vec![[56.5, 78.5]]]);
        let told = format!("{s:?}");
        let expected = "Sample { letters: 7, strokes: 2, points: 4, checked: false }";
        assert_eq!(told, expected);
        let skip = prepare(&tiny(), &s).unwrap_err();
        assert_eq!(skip, Skip::UnknownLetters("zerü".into()));
        assert_eq!(format!("{skip:?}"), "UnknownLetters(..)");
    }

    #[test]
    fn unknown_letters_are_named() {
        let go = |text| prepare(&tiny(), &sample(text, vec![wave(0, 10)])).unwrap_err();
        assert_eq!(go("ab ü"), Skip::UnknownLetters("ü".into()));
        // Each once, in order of first use.
        let skip = go("xaüxab");
        assert_eq!(skip, Skip::UnknownLetters("xü".into()));
        assert_eq!(
            skip.to_string(),
            "the model does not know these letters: xü"
        );
    }

    #[test]
    fn the_unit_does_not_matter() {
        let normal = |unit: f64| {
            let grow = |p: [f64; 2]| [p[0] * unit, p[1] * unit];
            let strokes = [wave(0, 60), wave(70, 60)];
            let strokes = strokes.map(|s| s.into_iter().map(grow).collect());
            let line = prepare(&tiny(), &sample("abca", strokes.into())).unwrap();
            Scale::of(&[&line]).normal(&line)
        };
        let one = normal(1.0);
        for unit in [0.01, 1000.0] {
            let other = normal(unit);
            assert_eq!(other.len(), one.len());
            for (a, b) in one.as_flattened().iter().zip(other.as_flattened()) {
                assert!((a - b).abs() <= 1e-4, "{unit}: {a} {b}");
            }
        }
    }

    /// Wavy lines of 100 points, each this many times larger.
    fn of_sizes(sizes: impl IntoIterator<Item = f64>) -> Vec<Sample> {
        let line = |size: f64| {
            let grow = |p: [f64; 2]| p.map(|v| v * size);
            sample("abca", vec![wave(0, 100).into_iter().map(grow).collect()])
        };
        sizes.into_iter().map(line).collect()
    }

    const NONE: [usize; 0] = [];

    /// The samples that are skipped, all for the same reason.
    fn that_jump(samples: &[Sample]) -> Vec<usize> {
        let all = prepare_all(&tiny(), samples).into_iter().enumerate();
        let skip = |(i, line): (usize, Result<Prepared, Skip>)| Some((i, line.err()?));
        let (places, why): (Vec<_>, Vec<_>) = all.filter_map(skip).unzip();
        assert!(why.iter().all(|skip| *skip == Skip::Jumps), "{why:?}");
        places
    }

    #[test]
    fn a_line_that_jumps_is_skipped() {
        for far in [3e4, 1e5, 1e20, -1e5] {
            for (point, axis) in [(99, 0), (99, 1), (50, 0), (0, 1)] {
                for checked in [false, true] {
                    let mut samples = of_sizes([1.0; 61]);
                    samples[7].strokes[0][point][axis] = far;
                    samples[7].checked = checked;
                    assert_eq!(that_jump(&samples), [7], "{far} {point} {axis}");
                }
            }
        }
    }

    #[test]
    fn several_lines_that_jump_are_skipped() {
        let mut samples = of_sizes([1.0; 70]);
        let bad: Vec<usize> = (0..70).step_by(7).collect();
        for i in &bad {
            samples[*i].strokes[0][99][0] = 1e5;
        }
        assert_eq!(that_jump(&samples), bad);
        // Of two lines the larger one is wrong.
        assert_eq!(that_jump(&samples[..2]), [0]);
    }

    #[test]
    fn writing_of_other_sizes_stays() {
        // Most lines of size 1, others up to 5 times larger and smaller.
        let sizes = [1.0, 5.0, 1.0, 0.2, 1.0, 0.04, 1.0, 3.0, 1.0];
        assert_eq!(that_jump(&of_sizes(sizes)), NONE);
        // As many small as large ones.
        assert_eq!(that_jump(&of_sizes([1.0, 5.0, 1.0, 5.0])), NONE);
        assert_eq!(that_jump(&of_sizes([3.0; 9])), NONE);
        assert_eq!(that_jump(&of_sizes([7e6])), NONE);
        assert_eq!(that_jump(&[]), NONE);
    }

    /// Pens that only went to the right, but in one line.
    #[test]
    fn flat_lines_do_not_make_the_others_jump() {
        let flat = || {
            sample(
                "abca",
                vec![(0..100).map(|i| [f64::from(i), 0.0]).collect()],
            )
        };
        let mut samples = vec![flat(); 9];
        samples[4] = of_sizes([1.0]).remove(0);
        assert_eq!(that_jump(&samples), NONE);
        samples[4].strokes[0][50][1] = 1e5;
        assert_eq!(that_jump(&samples), [4]);
    }

    /// Without a line that jumps the scale has the numbers it always had.
    #[test]
    fn the_scale_of_good_lines_is_the_same_to_the_last_bit() {
        let samples = of_sizes([1.0, 0.7, 5.0, 1.3, 0.2]);
        let m = tiny();
        let alone: Vec<Prepared> = samples.iter().map(|s| prepare(&m, s).unwrap()).collect();
        let all: Vec<Prepared> = prepare_all(&m, &samples)
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let bits = |lines: &[Prepared]| {
            let scale = Scale::of(&lines.iter().collect::<Vec<_>>());
            [scale.mean, scale.std].map(|v| v.map(f32::to_bits))
        };
        assert_eq!(bits(&all), bits(&alone));
        // As written down before lines were skipped.
        assert_eq!(
            bits(&all),
            [[1070584352, 1015437637], [1071376137, 1085833300]]
        );
    }

    #[test]
    fn the_scale_is_of_all_lines() {
        let line = |points| Prepared {
            text: Vec::new(),
            points,
            checked: false,
            places: Vec::new(),
        };
        let first = line(vec![[1.0, 2.0, 0.0]]);
        let second = line(vec![[3.0, 8.0, 0.0], [5.0, 5.0, 1.0]]);
        let scale = Scale::of(&[&first, &second]);
        assert_eq!(scale.mean, [3.0, 5.0]);
        assert_eq!(scale.std, [(8.0_f32 / 3.0).sqrt(), 6.0_f32.sqrt()]);
        let normal = scale.normal(&second);
        assert_eq!(normal[0], [0.0, 3.0 / 6.0_f32.sqrt(), 0.0]);
        assert_eq!(normal[1][2], 1.0);
        assert_eq!(Line::new(&scale, &second).steps, normal);
    }

    #[test]
    fn a_step_that_never_changes_gives_numbers() {
        let flat = Prepared {
            text: Vec::new(),
            points: vec![[0.1, 0.0, 0.0]; 3],
            checked: false,
            places: Vec::new(),
        };
        for lines in [&[&flat][..], &[]] {
            let normal = Scale::of(lines).normal(&flat);
            assert!(normal.as_flattened().iter().all(|v| v.is_finite()));
        }
    }
}
