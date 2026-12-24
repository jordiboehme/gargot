//! Marks: finding a letter in the ink, and drawing its accent, tail or bar.
//!
//! Everything here is in cap heights: a capital letter is 1 high. x goes
//! right, y down.

use std::f64::consts::PI;

use kurbo::{Affine, Point, Rect, Vec2};

use crate::letters::Mark;
use crate::net::Rng;
use crate::phrase::Strokes;

/// The fewest points a letter that was really written has.
const MIN_POINTS: usize = 5;
/// The narrowest and widest a letter is, in x heights.
const WIDTHS: std::ops::RangeInclusive<f64> = 0.2..=2.5;
/// How far outside a letter's box the reader may have read it, in x heights.
const READ_NEAR: f64 = 0.35;
/// How far below y = 0 the foot of a letter on the baseline may be.
const LOWEST_FOOT: f64 = 0.06;

/// Where a letter is.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Letter {
    pub bounds: Rect,
    /// False when the ink and the reader do not agree on the place, so
    /// `bounds` is an estimate.
    pub clear: bool,
}

impl Letter {
    /// An unclear letter with its height: that of the ink where it is,
    /// whichever letter the network was looking at, else the one a `base`
    /// has. The reader says where a letter is in the line, not how high it
    /// reaches.
    pub(crate) fn on_the_line(mut self, s: &Strokes, base: char, x_height: f64) -> Letter {
        if self.clear {
            return self;
        }
        let tall = base.is_ascii_uppercase() || base.is_ascii_digit() || "bdfhklt".contains(base);
        let top = if tall { -1.0 } else { -x_height };
        let middle = self.bounds.center().x;
        let here = |p: &Point| (p.x - middle).abs() < 0.4 * x_height;
        let ink = around(s.0.iter().flatten().map(|p| p.0).filter(here));
        // Ink that ends elsewhere is a dot or belongs to a neighbour.
        let edge = |found: Option<f64>, usual: f64| {
            found
                .filter(|y| (y - usual).abs() < 0.3 * x_height)
                .unwrap_or(usual)
        };
        self.bounds.y0 = edge(ink.map(|b| b.y0), top);
        self.bounds.y1 = edge(ink.map(|b| b.y1), 0.0);
        self
    }
}

/// The box around `points`, `None` without any.
pub(crate) fn around(points: impl IntoIterator<Item = Point>) -> Option<Rect> {
    points
        .into_iter()
        .map(|p| Rect::from_points(p, p))
        .reduce(|a, b| a.union(b))
}

fn points_of(s: &Strokes, letter: usize) -> impl Iterator<Item = Point> {
    let all = s.0.iter().flatten();
    all.filter(move |p| p.1 == letter).map(|p| p.0)
}

/// The box of a letter without the few points at its start that are still
/// the end of the letter before.
fn own_box(s: &Strokes, letter: usize) -> Option<Rect> {
    let before = letter
        .checked_sub(1)
        .and_then(|before| around(points_of(s, before)));
    let own = || points_of(s, letter).filter(|p| before.is_none_or(|b| p.x > b.x1));
    let most = 10 * own().count() >= 7 * points_of(s, letter).count();
    if most {
        around(own())
    } else {
        around(points_of(s, letter))
    }
}

/// Finds the letter with the number `letter`. `read_at` is where the
/// reader read it.
pub(crate) fn find_letter(
    s: &Strokes,
    letter: usize,
    read_at: Option<Point>,
    x_height: f64,
) -> Letter {
    let middle = |index: usize| Some(around(points_of(s, index))?.center().x);
    let before = letter.checked_sub(1).and_then(middle);
    let after = middle(letter + 1);
    let written = own_box(s, letter);
    if let Some(bounds) = written {
        let x = bounds.center().x;
        let near = bounds.inflate(READ_NEAR * x_height, READ_NEAR * x_height);
        // A thin letter (an i, an l) is a tall one.
        let width = bounds.width() / x_height;
        let sized = width <= *WIDTHS.end()
            && (width >= *WIDTHS.start() || bounds.height() >= 0.5 * x_height);
        let clear = points_of(s, letter).count() >= MIN_POINTS
            && sized
            && before.is_none_or(|b| b < x)
            && after.is_none_or(|a| x < a)
            && read_at.is_none_or(|p| near.contains(p));
        if clear || read_at.is_none() {
            return Letter { bounds, clear };
        }
    }
    // The best guess: where the reader read it, else between its neighbours.
    let top = read_at.unwrap_or_else(|| {
        let x = match (before, after) {
            (Some(b), Some(a)) => b.midpoint(a),
            (Some(x), None) | (None, Some(x)) => x,
            (None, None) => 0.0,
        };
        Point::new(x, -x_height)
    });
    let half = Vec2::new(x_height / 2.0, 0.0);
    Letter {
        bounds: Rect::from_points(top - half, top + half + Vec2::new(0.0, x_height)),
        clear: false,
    }
}

/// Adds `mark` to the letter with the number `letter`, a `base` that is
/// at `at`. [`remove_dots`] took the dot of an i or j before.
pub(crate) fn add_mark(
    s: &mut Strokes,
    letter: usize,
    base: char,
    at: &Letter,
    mark: Mark,
    x_height: f64,
    rng: &mut Rng,
) {
    let mut bounds = at.bounds;
    if matches!(base, 'i' | 'j')
        && at.clear
        && let Some(stem) = around(points_of(s, letter))
    {
        bounds = stem;
    }
    // Letters with a mark below stand on the baseline. What reaches lower is
    // the tail of a neighbour, and what ends higher lost its foot to one.
    if matches!(mark, Mark::Cedilla | Mark::Ogonek | Mark::CommaBelow) && at.clear {
        bounds.y1 = bounds.y1.clamp(0.0, LOWEST_FOOT).max(bounds.y0);
    }
    let crossing = |height: f64| stem_x(s, letter, base, &bounds, height);
    let strokes = shape(mark, base, &bounds, x_height, crossing);
    let Some(size) = around(strokes.iter().flatten().copied()) else {
        return;
    };
    let vary = Affine::translate(Vec2::new(
        rng.around(0.04 * x_height),
        rng.around(0.04 * x_height),
    )) * Affine::translate(size.center().to_vec2())
        * Affine::rotate(rng.around(6.0_f64.to_radians()))
        * Affine::scale(1.0 + rng.around(0.08))
        * Affine::translate(-size.center().to_vec2());
    let own = |stroke: Vec<Point>| stroke.into_iter().map(|p| (vary * p, letter)).collect();
    s.0.extend(strokes.into_iter().map(own));
}

/// Takes away the dots of `losing`, letters with their number that get a
/// mark in place of it. The network may have been looking at another letter
/// when it made a dot, so the nearest one above counts, unless it is the only
/// one of another i or j that is nearer to it.
pub(crate) fn remove_dots(
    s: &mut Strokes,
    letters: &[char],
    losing: &[(usize, Letter)],
    x_height: f64,
) {
    let near = 0.6 * x_height;
    let keeps =
        |i: &usize| matches!(letters[*i], 'i' | 'j') && losing.iter().all(|(lost, _)| lost != i);
    // Where the stems of the others are, without their dots.
    let others: Vec<f64> = (0..letters.len())
        .filter(keeps)
        .filter_map(|i| {
            let stem = points_of(s, i).filter(|p| p.y > -1.1 * x_height);
            Some(around(stem)?.center().x)
        })
        .collect();
    for (_, at) in losing {
        let middle = at.bounds.center().x;
        let dots: Vec<(usize, f64)> =
            s.0.iter()
                .enumerate()
                .filter_map(|(i, stroke)| {
                    let b = around(stroke.iter().map(|p| p.0))?;
                    let is_dot = b.width().max(b.height()) < 0.35 * x_height
                        && b.center().y < at.bounds.y1 - near;
                    is_dot.then_some((i, b.center().x))
                })
                .collect();
        let nearest = dots
            .iter()
            .map(|(i, x)| (*i, *x, (x - middle).abs()))
            .filter(|dot| dot.2 < near)
            .min_by(|a, b| a.2.total_cmp(&b.2));
        let Some((i, x, away)) = nearest else {
            continue;
        };
        let only_dot = |stem: &f64| {
            let its = |dot: &&(usize, f64)| (dot.1 - stem).abs() < near;
            (x - stem).abs() < away && dots.iter().filter(its).count() == 1
        };
        if !others.iter().any(only_dot) {
            s.0.remove(i);
        }
    }
}

/// Where the stem of a letter is at the height `y`: the right side of a d,
/// the left side of every other letter.
fn stem_x(s: &Strokes, letter: usize, base: char, bounds: &Rect, y: f64) -> f64 {
    let band = 0.12 * bounds.height();
    let xs = points_of(s, letter)
        .filter(|p| (p.y - y).abs() < band)
        .map(|p| p.x);
    let found = if base == 'd' {
        xs.max_by(f64::total_cmp)
    } else {
        xs.min_by(f64::total_cmp)
    };
    found.unwrap_or(if base == 'd' { bounds.x1 } else { bounds.x0 })
}

/// Points on an ellipse, from one angle to another in degrees: 0 is right,
/// 90 is down.
pub(crate) fn arc(centre: Point, rx: f64, ry: f64, from: f64, to: f64) -> Vec<Point> {
    let n = ((to - from).abs() / 15.0).ceil().max(2.0) as usize;
    (0..=n)
        .map(|i| {
            let a = (from + (to - from) * i as f64 / n as f64).to_radians();
            centre + Vec2::new(rx * a.cos(), ry * a.sin())
        })
        .collect()
}

/// The strokes of `mark` for a letter in `b`. `stem` gives the place of the
/// letter's stem at a height.
fn shape(
    mark: Mark,
    base: char,
    b: &Rect,
    x_height: f64,
    stem: impl Fn(f64) -> f64,
) -> Vec<Vec<Point>> {
    let x = x_height;
    let (above, below) = (
        Point::new(b.center().x, b.y0),
        Point::new(b.center().x, b.y1),
    );
    // In x heights from the middle of the letter's top or bottom.
    let line = |from: Point, points: &[(f64, f64)]| -> Vec<Point> {
        points
            .iter()
            .map(|(dx, dy)| from + Vec2::new(dx * x, dy * x))
            .collect()
    };
    let up = |dx: f64, dy: f64| above + Vec2::new(dx * x, dy * x);
    let acute = |shift: f64| line(above, &[(shift + 0.25, -0.58), (shift - 0.08, -0.23)]);
    match mark {
        Mark::Diaeresis => vec![
            line(above, &[(-0.23, -0.42), (-0.21, -0.28)]),
            line(above, &[(0.21, -0.42), (0.23, -0.28)]),
        ],
        Mark::Acute => vec![acute(0.0)],
        Mark::Grave => vec![line(above, &[(-0.25, -0.58), (0.08, -0.23)])],
        Mark::DoubleAcute => vec![acute(-0.175), acute(0.175)],
        Mark::Circumflex => vec![line(above, &[(-0.22, -0.26), (0.0, -0.56), (0.22, -0.26)])],
        Mark::Caron => vec![line(above, &[(-0.22, -0.56), (0.0, -0.26), (0.22, -0.56)])],
        Mark::Tilde => vec![
            (0..=16)
                .map(|i| {
                    let t = f64::from(i) / 16.0;
                    up(0.7 * (t - 0.5), -0.36 - 0.1 * (2.0 * PI * t).sin())
                })
                .collect(),
        ],
        Mark::Breve => vec![arc(up(0.0, -0.52), 0.22 * x, 0.25 * x, 170.0, 10.0)],
        Mark::Ring => vec![arc(up(0.0, -0.36), 0.13 * x, 0.13 * x, -90.0, 275.0)],
        Mark::Dot => vec![line(above, &[(-0.02, -0.4), (0.02, -0.32)])],
        Mark::Cedilla => {
            let mut hook = line(below, &[(0.0, 0.0), (-0.03, 0.13)]);
            let centre = below + Vec2::new(-0.02 * x, 0.26 * x);
            hook.extend(arc(centre, 0.16 * x, 0.13 * x, -80.0, 130.0));
            vec![hook]
        }
        Mark::Ogonek => {
            let start = Point::new(b.x1 - 0.1 * x, b.y1 - 0.03 * x);
            let mut hook = vec![start];
            let centre = start + Vec2::new(0.06 * x, 0.2 * x);
            hook.extend(arc(centre, 0.14 * x, 0.14 * x, 210.0, 60.0));
            vec![hook]
        }
        Mark::CommaBelow => vec![line(below, &[(0.05, 0.15), (-0.05, 0.4)])],
        Mark::Hook => {
            let corner = Point::new(b.x1, b.y0);
            vec![line(corner, &[(0.2, -0.05), (0.12, 0.25)])]
        }
        Mark::Bar => {
            let down = if base == 'd' { 0.25 } else { 0.5 };
            let y = b.y0 + down * b.height();
            let rise = if matches!(base, 'l' | 'L') { 0.1 } else { 0.0 };
            let at = Point::new(stem(y), y);
            vec![line(at, &[(-0.25, rise), (0.25, -rise)])]
        }
        Mark::Slash => {
            let (c, h) = (b.center(), b.height() / 2.0 + 0.1 * x);
            let w = (b.width() / 2.0 + 0.1 * x).min(0.75 * h);
            vec![vec![c + Vec2::new(-w, h), c + Vec2::new(w, -h)]]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The height of an x in cap heights, about as the real model has it.
    const X: f64 = 0.5;

    /// A letter of the test: a zigzag as wide and high as given, on y = 0.
    fn letter(x: f64, width: f64, height: f64, index: usize) -> Vec<(Point, usize)> {
        (0..=10)
            .map(|i| {
                let t = f64::from(i) / 10.0;
                let y = if i % 2 == 0 { 0.0 } else { -height };
                (Point::new(x + t * width, y), index)
            })
            .collect()
    }

    /// An i: a stem and its dot.
    fn i(x: f64, index: usize) -> Vec<Vec<(Point, usize)>> {
        let line = |from: f64, to: f64| {
            (0..=6)
                .map(|k| {
                    (
                        Point::new(x, from + (to - from) * f64::from(k) / 6.0),
                        index,
                    )
                })
                .collect()
        };
        vec![line(-X, 0.0), line(-0.8, -0.77)]
    }

    /// Three letters 0.4 wide, 0.6 apart.
    fn three(height: f64) -> Strokes {
        Strokes(
            (0..3)
                .map(|k| letter(k as f64 * 0.6, 0.4, height, k))
                .collect(),
        )
    }

    fn on_second(mark: Mark, base: char, height: f64, seed: u64) -> (Letter, Vec<Vec<Point>>) {
        let mut s = three(height);
        let at = find_letter(&s, 1, Some(Point::new(0.8, -0.2)), X);
        assert!(at.clear, "{mark:?}");
        add_mark(&mut s, 1, base, &at, mark, X, &mut Rng::new(seed));
        let new = s.0.split_off(3);
        assert!(new.iter().flatten().all(|p| p.1 == 1 && p.0.is_finite()));
        assert!(
            !new.is_empty() && new.iter().all(|s| s.len() >= 2),
            "{mark:?}"
        );
        let points = |s: Vec<(Point, usize)>| s.into_iter().map(|p| p.0).collect();
        (at, new.into_iter().map(points).collect())
    }

    fn bounds(strokes: &[Vec<Point>]) -> Rect {
        around(strokes.iter().flatten().copied()).unwrap()
    }

    #[test]
    fn a_mark_sits_over_its_letter() {
        use Mark::*;
        for mark in [
            Diaeresis,
            Acute,
            Grave,
            Circumflex,
            Tilde,
            Ring,
            Caron,
            DoubleAcute,
            Breve,
            Dot,
        ] {
            for seed in 0..10 {
                for (base, height) in [('u', X), ('U', 1.0)] {
                    let (at, new) = on_second(mark, base, height, seed);
                    let mark_box = bounds(&new);
                    let middle = mark_box.center().x;
                    assert!((at.bounds.x0..at.bounds.x1).contains(&middle), "{mark:?}");
                    assert!(mark_box.y1 < at.bounds.y0, "{mark:?} {mark_box:?}");
                    assert!(
                        mark_box.y0 > at.bounds.y0 - 0.9 * X,
                        "{mark:?} {mark_box:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_mark_below_hangs_under_the_line() {
        // The network took the foot of the letter for the next one.
        let letter = (0..10).map(|k| {
            let y = if k % 2 == 0 { -0.5 } else { -0.12 };
            (Point::new(0.05 * f64::from(k), y), 0)
        });
        let s = Strokes(vec![letter.collect()]);
        for (base, mark) in [
            ('a', Mark::Ogonek),
            ('c', Mark::Cedilla),
            ('s', Mark::CommaBelow),
        ] {
            let mut s = s.clone();
            let at = find_letter(&s, 0, None, 0.5);
            add_mark(&mut s, 0, base, &at, mark, 0.5, &mut Rng::new(1));
            let low = s.0[1..].iter().flatten().map(|p| p.0.y).fold(0.0, f64::max);
            assert!(low > 0.09, "{mark:?} {low}");
        }
    }

    #[test]
    fn marks_below_sit_below() {
        for mark in [Mark::Cedilla, Mark::Ogonek, Mark::CommaBelow] {
            for seed in 0..10 {
                let (at, new) = on_second(mark, 's', X, seed);
                let found = bounds(&new);
                assert!(found.y0 > at.bounds.y1 - 0.15 * X, "{mark:?}");
                assert!(found.y1 > at.bounds.y1 + 0.2 * X, "{mark:?}");
                assert!(found.y1 < at.bounds.y1 + 0.7 * X, "{mark:?}");
            }
        }
    }

    #[test]
    fn a_neighbours_tail_does_not_push_a_mark_down() {
        // The end of a g before the letter was taken for a part of it.
        let mut s = three(X);
        s.0[1].push((Point::new(0.6, 0.45), 1));
        for mark in [Mark::Cedilla, Mark::Ogonek, Mark::CommaBelow] {
            let mut s = s.clone();
            let at = find_letter(&s, 1, None, X);
            add_mark(&mut s, 1, 'e', &at, mark, X, &mut Rng::new(1));
            let mark = around(s.0[3].iter().map(|p| p.0)).unwrap();
            assert!(mark.y0 < 0.15 && mark.y1 < 0.7 * X, "{mark:?}");
        }
    }

    #[test]
    fn the_end_of_the_letter_before_does_not_count() {
        let mut s = three(X);
        let clean = find_letter(&s, 1, None, X).bounds;
        // Two points at the foot of the letter before.
        let stray = [(Point::new(0.1, 0.02), 1), (Point::new(0.3, 0.05), 1)];
        s.0[1].splice(0..0, stray);
        let at = find_letter(&s, 1, None, X);
        assert!(at.clear);
        assert_eq!(at.bounds, clean);
        // The bar of a T over half of an o takes nothing from the o.
        let mut s = three(X);
        s.0[0].push((Point::new(0.8, -1.0), 0));
        assert_eq!(find_letter(&s, 1, None, X).bounds, clean);
    }

    #[test]
    fn a_slash_is_steep_on_a_wide_letter() {
        let mut s = Strokes(vec![letter(0.0, 1.0, X, 0)]);
        let at = find_letter(&s, 0, None, X);
        add_mark(&mut s, 0, 'o', &at, Mark::Slash, X, &mut Rng::new(1));
        let slash = around(s.0[1].iter().map(|p| p.0)).unwrap();
        assert!(slash.height() > slash.width(), "{slash:?}");
    }

    #[test]
    fn a_bar_crosses_the_stem() {
        // A d: its stem on the right; an l and a D on their left.
        for (base, stem) in [('d', 0.4), ('l', 0.0), ('D', 0.0), ('L', 0.0)] {
            let mut body = letter(0.0, 0.4, 0.05, 0);
            body.extend((0..=20).map(|k| (Point::new(stem, -f64::from(k) / 20.0), 0)));
            let mut s = Strokes(vec![body]);
            let at = find_letter(&s, 0, None, X);
            add_mark(&mut s, 0, base, &at, Mark::Bar, X, &mut Rng::new(1));
            let bar = around(s.0[1].iter().map(|p| p.0)).unwrap();
            assert!(
                bar.x0 < stem - 0.05 && bar.x1 > stem + 0.05,
                "{base} {bar:?}"
            );
            assert!(bar.y0 > -1.0 && bar.y1 < 0.0, "{base} {bar:?}");
        }
        let (at, new) = on_second(Mark::Slash, 'o', X, 1);
        let slash = bounds(&new);
        assert!(slash.height() > at.bounds.height() && slash.contains(at.bounds.center()));
        let (at, new) = on_second(Mark::Hook, 't', 0.9, 1);
        assert!(bounds(&new).x0 > at.bounds.center().x);
        assert!(bounds(&new).y1 < at.bounds.center().y);
    }

    #[test]
    fn i_loses_its_dot_only() {
        let mut s = Strokes([i(0.0, 0), i(0.35, 1), i(0.7, 2)].concat());
        let at = find_letter(&s, 1, Some(Point::new(0.35, -0.2)), X);
        remove_dots(&mut s, &['i'; 3], &[(1, at)], X);
        add_mark(&mut s, 1, 'i', &at, Mark::Acute, X, &mut Rng::new(1));
        let count = |index| s.0.iter().filter(|s| s[0].1 == index).count();
        assert_eq!([count(0), count(1), count(2)], [2, 2, 2]);
        let of_middle: Vec<Rect> =
            s.0.iter()
                .filter(|s| s[0].1 == 1)
                .map(|s| around(s.iter().map(|p| p.0)).unwrap())
                .collect();
        // The accent is over the stem, not over where the dot was.
        assert!(
            of_middle[1].y1 < -X && of_middle[1].y0 > -X - 0.9 * X,
            "{of_middle:?}"
        );
        assert!(of_middle[1].height() > 0.1, "{of_middle:?}");
    }

    #[test]
    fn a_letter_out_of_order_is_not_clear() {
        let mut s = three(X);
        for p in &mut s.0[1] {
            p.0.x += 1.4;
        }
        assert!(!find_letter(&s, 1, None, X).clear);
    }

    #[test]
    fn a_letter_read_elsewhere_is_not_clear() {
        let s = three(X);
        assert!(find_letter(&s, 1, Some(Point::new(0.8, -0.2)), X).clear);
        assert!(!find_letter(&s, 1, Some(Point::new(1.4, -0.2)), X).clear);
    }

    #[test]
    fn an_unclear_letter_still_gets_its_mark() {
        let mut s = three(X);
        s.0.remove(1);
        let read = Point::new(0.8, -0.3);
        let at = find_letter(&s, 1, Some(read), X);
        assert!(!at.clear);
        add_mark(&mut s, 1, 'u', &at, Mark::Diaeresis, X, &mut Rng::new(1));
        let mark = around(s.0[2..].iter().flatten().map(|p| p.0)).unwrap();
        assert!(
            (mark.center().x - read.x).abs() < X && mark.y1 < read.y,
            "{mark:?}"
        );
        // Without any trace of it: between its neighbours.
        let at = find_letter(&three(X), 7, None, X);
        assert!(!at.clear && at.bounds.is_finite());
        assert!(
            find_letter(&Strokes::default(), 0, None, X)
                .bounds
                .is_finite()
        );
    }

    #[test]
    fn an_unclear_letter_stands_on_the_line() {
        // The reader may see a letter at its foot or at its top.
        for y in [0.05, -0.2, -0.9] {
            for (base, top) in [('u', -X), ('g', -X), ('i', -X), ('U', -1.0), ('d', -1.0)] {
                let mut s = three(X);
                s.0.remove(1);
                let at = find_letter(&s, 1, Some(Point::new(0.8, y)), X).on_the_line(&s, base, X);
                assert!(!at.clear);
                assert_eq!((at.bounds.y0, at.bounds.y1), (top, 0.0), "{base} {y}");
                assert!((at.bounds.center().x - 0.8).abs() < 1e-9);
            }
        }
        // What was found stays as it is.
        let at = find_letter(&three(X), 1, None, X);
        assert_eq!(at.on_the_line(&three(X), 'U', X).bounds, at.bounds);
    }

    #[test]
    fn ink_under_another_number_says_how_high_a_letter_is() {
        // The second letter hangs a little low, and the network was at the
        // third when it wrote it.
        let mut s = three(X);
        for p in &mut s.0[1] {
            *p = (p.0 + Vec2::new(0.0, 0.08), 2);
        }
        let read = Some(Point::new(0.8, -0.3));
        let at = find_letter(&s, 1, read, X).on_the_line(&s, 'u', X);
        assert!(!at.clear);
        assert!((at.bounds.y0 + X - 0.08).abs() < 1e-9 && (at.bounds.y1 - 0.08).abs() < 1e-9);
        // A tail from the line above or a neighbour says nothing.
        s.0[1].extend([(Point::new(0.8, 0.5), 2), (Point::new(0.8, -1.2), 2)]);
        let at = find_letter(&s, 1, read, X).on_the_line(&s, 'u', X);
        assert_eq!((at.bounds.y0, at.bounds.y1), (-X, 0.0));
    }

    /// Takes the dot of the second of `word`'s letters, 0.35 apart, and says
    /// where dots are left.
    fn dots_left(word: &str, mut s: Strokes) -> Vec<f64> {
        let word: Vec<char> = word.chars().collect();
        let at = find_letter(&s, 1, None, X);
        remove_dots(&mut s, &word, &[(1, at)], X);
        let boxes = s.0.iter().map(|s| around(s.iter().map(|p| p.0)).unwrap());
        boxes
            .filter(|b| b.height() < 0.1)
            .map(|b| b.center().x)
            .collect()
    }

    #[test]
    fn a_neighbour_keeps_its_dot() {
        let ink = [i(0.0, 0), i(0.25, 1), i(0.5, 2)].concat();
        // The network wrote no dot for the second.
        let mut s = Strokes(ink.clone());
        s.0.remove(3);
        assert_eq!(dots_left("iii", s.clone()), [0.0, 0.5]);
        // The dot after an l is the one that was meant, only too far right.
        s.0.remove(1);
        assert_eq!(dots_left("lil", s), [0.0; 0]);
        // All are there, but a little too far right: one goes, not none.
        let mut s = Strokes(ink);
        for k in [1, 3, 5] {
            for p in &mut s.0[k] {
                p.0.x += 0.15;
            }
        }
        assert_eq!(dots_left("iii", s).len(), 2);
    }
}
