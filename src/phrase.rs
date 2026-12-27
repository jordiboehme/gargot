//! Writing a piece of text inside a phrase.
//!
//! Alone, a short text comes out badly: the network stops before the last
//! letter is done, and the reader was taught on whole lines and cannot
//! judge a single word. So the text is written and read between a few
//! common words, and only its own strokes are kept.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use kurbo::{Affine, Point};

use crate::marks::around;
use crate::model::Model;
use crate::reader::{Reading, read_as, read_many};
use crate::writer::{self, Ink, InkPoint};

/// What stands around the text.
const BEFORE: &str = "in the ";
const AFTER: &str = " and the";
const LEAST_LETTERS: usize = 5;

/// Pen strokes, each point with the letter of the text it belongs to. x
/// goes right, y down.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Strokes(pub Vec<Vec<(Point, usize)>>);

impl Strokes {
    pub(crate) fn map(&mut self, to: Affine) {
        for (p, _) in self.0.iter_mut().flatten() {
            *p = to * *p;
        }
    }
}

/// A text written once.
#[derive(Debug, Clone)]
pub(crate) struct Piece {
    /// In the units after mean and std.
    pub strokes: Strokes,
    /// Where the reader read each letter; empty when it could not.
    pub read_at: Vec<Point>,
    /// The feet of the letters around the text, which stand on the same line.
    pub beside: Vec<Point>,
    /// How well it reads; lower is better.
    pub score: f32,
}

/// Writes each of the `texts` (numbers of the alphabet) once, side by side.
/// `None` when `cancel` was set meanwhile.
pub(crate) fn write_many(
    m: &Model,
    texts: &[&[usize]],
    bias: f32,
    seeds: &[u64],
    cancel: &AtomicBool,
) -> Option<Vec<Piece>> {
    let start = frame(m).0.len();
    let all = write_framed(m, texts, bias, seeds, cancel)?;
    let pieces = texts.iter().zip(all).map(|(text, all)| {
        let Framed {
            phrase,
            ink,
            reading,
        } = all;
        let range = start..start + text.len();
        let positions = ink.positions(m);
        let read_at = reading.at.get(range.clone()).unwrap_or_default();
        Piece {
            read_at: read_at.iter().map(|i| positions[*i]).collect(),
            beside: feet_beside(&positions, &ink, &phrase, &range, m),
            strokes: cut_out(&positions, &ink, range),
            score: text_score(reading.score, phrase.len(), text.len()),
        }
    });
    Some(pieces.collect())
}

/// A text between the words around it, written and read back.
struct Framed {
    phrase: Vec<usize>,
    ink: Ink,
    reading: Reading,
}

fn write_framed(
    m: &Model,
    texts: &[&[usize]],
    bias: f32,
    seeds: &[u64],
    cancel: &AtomicBool,
) -> Option<Vec<Framed>> {
    let (before, after) = frame(m);
    let phrases = texts.iter().map(|text| [&before, *text, &after].concat());
    let phrases: Vec<Vec<usize>> = phrases.collect();
    let each: Vec<&[usize]> = phrases.iter().map(Vec::as_slice).collect();
    let inks = writer::write_many(m, &each, bias, seeds, cancel)?;
    // Without any text neither network looks at it.
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let tries: Vec<(&Ink, &[usize])> = inks.iter().zip(each).collect();
    let readings = read_many(m, &tries, cancel)?;
    let all = phrases.into_iter().zip(inks).zip(readings);
    let framed = all.map(|((phrase, ink), reading)| Framed {
        phrase,
        ink,
        reading,
    });
    Some(framed.collect())
}

/// The feet of the letters in `phrase` that are not in `text`. None of them
/// reaches below the line.
fn feet_beside(
    positions: &[Point],
    ink: &Ink,
    phrase: &[usize],
    text: &Range<usize>,
    m: &Model,
) -> Vec<Point> {
    let letters = (0..phrase.len())
        .filter(|i| !text.contains(i) && m.alphabet()[phrase[*i]].is_ascii_alphabetic());
    let points = |i: usize| {
        let all = positions.iter().zip(&ink.points);
        all.filter(move |(_, p)| p.letter == i).map(|(at, _)| *at)
    };
    letters.filter_map(|i| foot(points(i))).collect()
}

/// The foot of a letter: the middle of its lower edge.
pub(crate) fn foot(letter: impl IntoIterator<Item = Point>) -> Option<Point> {
    around(letter).map(|b| Point::new(b.center().x, b.y1))
}

/// The numbers of the phrase before and after a text; nothing when the model
/// does not know them.
fn frame(m: &Model) -> (Vec<usize>, Vec<usize>) {
    match (numbers(m, BEFORE), numbers(m, AFTER)) {
        (Some(before), Some(after)) => (before, after),
        _ => (Vec::new(), Vec::new()),
    }
}

/// The numbers of the letters, when the model knows all.
pub(crate) fn numbers(m: &Model, text: &str) -> Option<Vec<usize>> {
    let number = |c| m.alphabet().iter().position(|a| *a == c);
    text.chars().map(number).collect()
}

/// Writes each of the `words` once, side by side, and keeps its first letter
/// only. The score is that of the word, and 1 more when the letter alone looks
/// like another one. It is infinite when the letter cannot be told from the
/// rest. `None` when `cancel` was set.
pub(crate) fn write_first_many(
    m: &Model,
    words: &[&str],
    bias: f32,
    seeds: &[u64],
    cancel: &AtomicBool,
) -> Option<Vec<Piece>> {
    let start = frame(m).0.len();
    let text = |word: &&str| {
        let first = word.chars().take(1).collect::<String>();
        let text = numbers(m, word).or_else(|| numbers(m, &first));
        text.unwrap_or_default()
    };
    let texts: Vec<Vec<usize>> = words.iter().map(text).collect();
    let each: Vec<&[usize]> = texts.iter().map(Vec::as_slice).collect();
    let all = write_framed(m, &each, bias, seeds, cancel)?;
    let pieces = texts.iter().zip(all).map(|(text, all)| {
        let Framed {
            phrase,
            ink,
            reading,
        } = all;
        let score = text_score(reading.score, phrase.len(), text.len());
        let positions = ink.positions(m);
        let first = first_letter(m, &ink, &positions, &reading.at, text, score, cancel);
        first.unwrap_or_else(|| Piece {
            strokes: cut_out(&positions, &ink, start..start + 1),
            read_at: Vec::new(),
            beside: Vec::new(),
            score: f32::INFINITY,
        })
    });
    let pieces = pieces.collect();
    // `first_letter` finds nothing either when it was stopped.
    (!cancel.load(Ordering::Relaxed)).then_some(pieces)
}

/// The first letter of the word `text`. The pen lifts after a
/// capital, so its strokes are those from the word's start up to the stroke
/// in which the next letter was read.
fn first_letter(
    m: &Model,
    ink: &Ink,
    positions: &[Point],
    at: &[usize],
    text: &[usize],
    score: f32,
    cancel: &AtomicBool,
) -> Option<Piece> {
    let (before, after) = frame(m);
    let start = before.len();
    // The strokes as ranges of points, and the stroke of a point.
    let mut strokes: Vec<Range<usize>> = Vec::new();
    let mut from = 0;
    for (i, p) in ink.points.iter().enumerate() {
        if p.lift || i + 1 == ink.points.len() {
            strokes.push(from..i + 1);
            from = i + 1;
        }
    }
    let stroke_of = |letter: usize| {
        let point = at.get(letter)?;
        strokes.iter().position(|s| s.contains(point))
    };
    let xs = |s: &Range<usize>| positions[s.clone()].iter().map(|p| p.x);
    // The phrase goes on with a space and a letter on both sides.
    let mut own = 0;
    if let Some(last) = start.checked_sub(2) {
        let last = stroke_of(last)?;
        let end = xs(&strokes[last]).fold(f64::NEG_INFINITY, f64::max);
        own = last + 1;
        // The bar of a t is made after the word.
        while strokes.get(own).is_some_and(|s| xs(s).all(|x| x < end)) {
            own += 1;
        }
    }
    let rest = if after.is_empty() {
        strokes.len()
    } else {
        stroke_of(start + text.len() + 1)?
    };
    let mut next = if text.len() > 1 {
        stroke_of(start + 1)?
    } else {
        rest
    };
    if own >= next || rest < next {
        return None;
    }
    let cap = m.header().cap_height;
    let whole: Vec<Vec<Point>> = strokes
        .iter()
        .map(|s| positions[s.clone()].to_vec())
        .collect();
    let kept = without_neighbours(&whole[own..next], cap);
    (own, next) = (own + kept.start, own + kept.end);
    // Read once more without the letters that only helped, as every letter.
    let ranges = strokes[..next].iter().chain(&strokes[rest..]);
    let alone = Ink {
        points: ranges
            .flat_map(|s| &ink.points[s.clone()])
            .copied()
            .collect(),
    };
    let letters = (0..m.alphabet().len()).filter(|i| m.alphabet()[*i].is_ascii_alphabetic());
    let letters: Vec<usize> = letters.collect();
    let phrases: Vec<Vec<usize>> = letters
        .iter()
        .map(|l| [&before, &[*l][..], &after].concat())
        .collect();
    let scores = read_as(m, &alone, &phrases, cancel)?;
    let best = letters
        .iter()
        .zip(&scores)
        .min_by(|a, b| a.1.total_cmp(b.1))?;
    let (found, wanted) = (m.alphabet()[*best.0], m.alphabet()[text[0]]);
    let own = whole[own..next].iter().filter(|s| !is_dot(s, cap));
    Some(Piece {
        strokes: Strokes(own.map(|s| s.iter().map(|p| (*p, 0)).collect()).collect()),
        read_at: vec![positions[at[start]]],
        beside: Vec::new(),
        score: score + f32::from(u8::from(!same_shape(found, wanted))),
    })
}

/// Which of the strokes around a capital are its own: those at both ends that
/// belong to the letter before or after are left out.
fn without_neighbours(strokes: &[Vec<Point>], cap_height: f64) -> Range<usize> {
    let mut next = strokes.len();
    while next > 1 && is_loose(&strokes[next - 1], &strokes[..next - 1], cap_height) {
        next -= 1;
    }
    // The end of the word before can be several strokes, such as an `e` in
    // two parts, that only together stand beside the capital.
    let loose = |k: &usize| is_loose(&strokes[..*k].concat(), &strokes[*k..next], cap_height);
    (1..next).rev().find(loose).unwrap_or(0)..next
}

/// Whether `stroke` is small and stands beside all `others`: it belongs to
/// the letter before or after, such as the bow of an a. The strokes of a
/// capital touch, or are tall.
fn is_loose(stroke: &[Point], others: &[Vec<Point>], cap_height: f64) -> bool {
    let (Some(one), Some(others)) = (
        around(stroke.iter().copied()),
        around(others.iter().flatten().copied()),
    ) else {
        return false;
    };
    let gap = (one.x0 - others.x1).max(others.x0 - one.x1);
    one.height() < 0.65 * cap_height.max(others.height()) && gap > 0.05 * cap_height
}

/// Whether a stroke is only a dot, which no capital has.
fn is_dot(stroke: &[Point], cap_height: f64) -> bool {
    around(stroke.iter().copied()).is_none_or(|b| b.width().max(b.height()) <= 0.12 * cap_height)
}

/// Whether two letters look the same on their own, but for their size.
fn same_shape(a: char, b: char) -> bool {
    let bar = |c| matches!(c, 'I' | 'l');
    a.eq_ignore_ascii_case(&b) || (bar(a) && bar(b))
}

/// The score of `text` letters in a phrase that scored `score`. All of the
/// phrase's loss counts for the text, so a try passes only when the text
/// itself reads well. A very short text counts as `LEAST_LETTERS`: one
/// letter cannot carry the small losses of all others.
fn text_score(score: f32, phrase: usize, text: usize) -> f32 {
    score * phrase as f32 / text.max(LEAST_LETTERS) as f32
}

/// The strokes of the letters `text` of the phrase, numbered from the text's
/// first letter.
///
/// The network is ahead of the pen: while it makes the last small stroke, such
/// as a full stop, it is at the space after the text already. So that space
/// counts for the text, unless the stroke is the first touch of the next word.
fn cut_out(positions: &[Point], ink: &Ink, text: Range<usize>) -> Strokes {
    let points: Vec<_> = positions.iter().copied().zip(&ink.points).collect();
    let strokes: Vec<_> = points.split_inclusive(|(_, p)| p.lift).collect();
    let count = |stroke: &[(Point, &InkPoint)], letters: Range<usize>| {
        let own = stroke.iter().filter(|(_, p)| letters.contains(&p.letter));
        own.count()
    };
    let has_text = |stroke: &[_]| 2 * count(stroke, text.start..text.end + 1) >= stroke.len();
    let surely = |stroke: &[_]| has_text(stroke) && count(stroke, text.clone()) > 0;
    let end = strokes.iter().filter(|s| surely(s)).copied().flatten();
    let end = end.map(|(at, _)| at.x).fold(f64::NEG_INFINITY, f64::max);
    let next = strokes.iter().filter(|s| !has_text(s)).copied().flatten();
    let next = next.filter(|(_, p)| p.letter > text.end);
    let next = next.map(|(at, _)| at.x).fold(f64::INFINITY, f64::min);
    let near = |stroke: &[(Point, &InkPoint)]| {
        let xs = stroke.iter().map(|(at, _)| at.x);
        let x = xs.sum::<f64>() / stroke.len() as f64;
        x - end < next - x
    };
    let letter = |l: usize| l.clamp(text.start, text.end - 1) - text.start;
    let own = strokes
        .iter()
        .filter(|s| !text.is_empty() && has_text(s) && (surely(s) || near(s)));
    let own = own.map(|s| s.iter().map(|(at, p)| (*at, letter(p.letter))).collect());
    Strokes(own.collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::PASS;
    use crate::testing::{real_model, tiny};

    fn write(m: &Model, text: &[usize], bias: f32, seed: u64) -> Piece {
        write_many(m, &[text], bias, &[seed], &AtomicBool::new(false))
            .unwrap()
            .remove(0)
    }

    #[test]
    fn a_small_stroke_beside_the_capital_is_another_letter() {
        let line = |a: (f64, f64), b: (f64, f64)| vec![Point::from(a), Point::from(b)];
        let stem = [line((0.0, 0.0), (0.0, -10.0))];
        for (stroke, loose) in [
            // The bow of an a behind it, and the end of an e before it.
            (line((3.0, -5.0), (5.0, 0.0)), true),
            (line((-6.0, -4.0), (-3.0, 0.0)), true),
            // The bar of an H and its second stem.
            (line((-1.0, -5.0), (5.0, -5.0)), false),
            (line((4.0, 0.0), (4.0, -9.0)), false),
        ] {
            assert_eq!(is_loose(&stroke, &stem, 10.0), loose, "{stroke:?}");
        }
    }

    #[test]
    fn the_rest_of_the_word_before_is_left_out() {
        let line = |a: (f64, f64), b: (f64, f64)| vec![Point::from(a), Point::from(b)];
        let t = [
            line((10.0, -10.0), (10.0, 0.0)),
            line((7.0, -10.0), (13.0, -10.0)),
        ];
        // The end of the e of "the" in two strokes, one above the other: each
        // hides that the other one is loose.
        let e = [
            line((0.0, -4.0), (2.0, 0.0)),
            line((1.0, -5.0), (3.0, -5.0)),
        ];
        let all = |parts: &[&[Vec<Point>]]| without_neighbours(&parts.concat(), 10.0);
        assert_eq!(all(&[&e, &t]), 2..4);
        assert_eq!(all(&[&e[..1], &t]), 1..3);
        assert_eq!(all(&[&t]), 0..2);
        // A letter after it goes too, and a dot is never all that is left.
        assert_eq!(all(&[&t, &[line((16.0, -4.0), (18.0, 0.0))]]), 0..2);
        let dot = [line((16.0, 0.0), (16.1, 0.0))];
        assert_eq!(all(&[&t[1..], &dot]), 0..1);
        // A hand that writes larger this time: its e is small beside its T.
        let larger = |s: &[Vec<Point>]| -> Vec<Vec<Point>> {
            let all = s
                .iter()
                .map(|s| s.iter().map(|p| (p.to_vec2() * 1.4).to_point()));
            all.map(Iterator::collect).collect()
        };
        assert_eq!(all(&[&larger(&e), &larger(&t)]), 2..4);
    }

    #[test]
    fn a_dot_is_small_both_ways() {
        let to = |x, y| [Point::ORIGIN, Point::new(x, y)];
        assert!(is_dot(&to(1.0, 1.0), 10.0) && is_dot(&[], 10.0));
        assert!(!is_dot(&to(0.0, 3.0), 10.0) && !is_dot(&to(3.0, 0.0), 10.0));
    }

    #[test]
    fn letters_that_look_alike_count_as_the_same() {
        assert!(same_shape('o', 'O') && same_shape('l', 'I') && same_shape('I', 'l'));
        assert!(!same_shape('a', 'O') && !same_shape('L', 'I'));
    }

    fn point(dx: f32, lift: bool, letter: usize) -> InkPoint {
        InkPoint {
            dx,
            dy: 0.0,
            lift,
            letter,
        }
    }

    #[test]
    fn only_the_strokes_of_the_text_are_kept() {
        // Letters 0 and 1 lead in, 2 and 3 are the text, 4 is the space after
        // it and 5 the next word.
        let ink = Ink {
            points: vec![
                point(1.0, false, 0),
                point(1.0, true, 1),
                // Mostly the text: its first point is still the lead-in's.
                point(1.0, false, 1),
                point(1.0, false, 2),
                point(1.0, true, 2),
                point(1.0, false, 3),
                point(1.0, true, 4),
                point(1.0, false, 5),
                point(1.0, false, 5),
            ],
        };
        let m = tiny();
        let strokes = cut_out(&ink.positions(&m), &ink, 2..4);
        let letters: Vec<Vec<usize>> = strokes
            .0
            .iter()
            .map(|s| s.iter().map(|p| p.1).collect())
            .collect();
        // Points of the neighbours in a kept stroke count for the nearest letter.
        assert_eq!(letters, [vec![0, 0, 0], vec![1, 1]]);
    }

    /// Strokes of a phrase whose text is the letters 2 and 3, 4 is the space
    /// after it and 5 the next word. Each is its x and its letters.
    fn kept(strokes: &[(f32, &[usize])]) -> Vec<f64> {
        let m = tiny();
        let mut ink = Ink { points: Vec::new() };
        let mut x = 0.0;
        for (at, letters) in strokes {
            for (i, letter) in letters.iter().enumerate() {
                let to = at + 0.01 * i as f32;
                ink.points
                    .push(point(to - x, i + 1 == letters.len(), *letter));
                x = to;
            }
        }
        let positions = ink.positions(&m);
        let starts: Vec<Point> = positions
            .iter()
            .enumerate()
            .filter(|(i, _)| *i == 0 || ink.points[i - 1].lift)
            .map(|(_, p)| *p)
            .collect();
        let kept = cut_out(&positions, &ink, 2..4);
        let place = |p: Point| starts.iter().position(|s| *s == p).unwrap();
        kept.0.iter().map(|s| place(s[0].0) as f64).collect()
    }

    #[test]
    fn a_last_small_stroke_is_kept() {
        // The network is at the space already while it makes the dot.
        let dot: &[usize] = &[3, 4, 4, 4, 4];
        let next: &[usize] = &[4, 5, 5, 5, 5];
        assert_eq!(kept(&[(1.0, &[2, 3]), (2.0, dot), (5.0, next)]), [0.0, 1.0]);
        // Even all of it: the dot is nearer to the text than to the next word.
        assert_eq!(
            kept(&[(1.0, &[2, 3]), (2.0, &[4, 4]), (5.0, next)]),
            [0.0, 1.0]
        );
        // The first touch of the next word stays out, and so does the end of
        // the word before.
        assert_eq!(
            kept(&[
                (0.0, &[0, 1, 1, 1]),
                (1.0, &[2, 3]),
                (5.0, &[4, 4]),
                (4.8, next)
            ]),
            [1.0]
        );
    }

    #[test]
    fn a_model_without_the_carrier_letters_writes_alone() {
        let piece = write(&tiny(), &[1, 2], 1.0, 3);
        assert!(piece.strokes.0.iter().flatten().all(|p| p.1 < 2));
        assert!(write_many(&tiny(), &[&[1]], 1.0, &[3], &AtomicBool::new(true)).is_none());
    }

    #[test]
    fn a_short_text_does_not_carry_the_whole_phrase() {
        // 15 letters read as 0.03 each on average.
        assert!(text_score(0.03, 15, 1) < PASS);
        assert!(text_score(0.03, 15, 0).is_finite());
        // One letter read wrong costs several units.
        assert!(text_score(3.0 / 15.0, 15, 1) > PASS);
        assert!((text_score(0.1, 24, 10) - 0.24).abs() < 1e-6);
    }

    #[test]
    #[ignore = "needs the real model"]
    fn the_last_strokes_stay() {
        let (m, _) = real_model();
        let narrow = 0.15 * m.header().cap_height;
        // How many thin strokes each ends with.
        let words = [("gave.", 1), ("ja!", 2), ("Tim?", 1)];
        let check = |(word, thin): (&str, usize)| {
            let number = |c| m.alphabet().iter().position(|a| *a == c).unwrap();
            let text: Vec<usize> = word.chars().map(number).collect();
            let tries = (0..6).map(|s| write(&m, &text, 1.3, s));
            let passed: Vec<Piece> = tries.filter(|p| p.score < PASS).collect();
            assert!(!passed.is_empty(), "{word}");
            for piece in &passed {
                let widths = piece.strokes.0.iter().rev().map(|s| {
                    let xs = s.iter().map(|p| p.0.x);
                    xs.clone().fold(f64::MIN, f64::max) - xs.fold(f64::MAX, f64::min)
                });
                let widths: Vec<f64> = widths.take(thin).collect();
                assert!(widths.iter().all(|w| *w < narrow), "{word} {widths:?}");
            }
        };
        std::thread::scope(|s| {
            for word in words {
                s.spawn(move || check(word));
            }
        });
    }

    #[test]
    #[ignore = "needs the real model"]
    fn short_words_pass() {
        let (m, _) = real_model();
        for word in ["am", "owner", "10"] {
            let text: Vec<usize> = word
                .chars()
                .map(|c| m.alphabet().iter().position(|a| *a == c).unwrap())
                .collect();
            let tries = (0..8).map(|s| write(&m, &text, 1.3, s));
            let passed: Vec<Piece> = tries.filter(|p| p.score < PASS).collect();
            assert!(passed.len() >= 3, "{word}: {} of 8", passed.len());
            for piece in &passed {
                let has = |i| piece.strokes.0.iter().flatten().any(|p| p.1 == i);
                assert!((0..text.len()).all(has), "{word}");
                assert_eq!(piece.read_at.len(), text.len());
            }
        }
    }
}
