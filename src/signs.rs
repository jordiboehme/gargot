//! Signs and letters the network cannot write, drawn as a hand would: a few
//! lines and curves, a little different each time.
//!
//! In cap heights, baseline at y = 0, y down, so a capital reaches -1. The
//! shapes are Gargot's own, not taken from a font.

use std::f64::consts::{PI, TAU};

use kurbo::{Affine, Point, Vec2};

use crate::marks::{Letter, arc, around};
use crate::net::Rng;
use crate::phrase::Strokes;

/// Draws `c`, its left edge at x = 0. `slant` is how far the writing around it leans to the right
/// per height.
pub(crate) fn sign(c: char, slant: f64, rng: &mut Rng) -> Vec<Vec<Point>> {
    let mut strokes = shape(c, rng.uniform() < 0.5);
    // A leaning bar would be a slash.
    let slant = if c == '|' { 0.0 } else { slant };
    vary(&mut strokes, slant, rng);
    let bounds = around(strokes.iter().flatten().copied()).unwrap_or_default();
    for p in strokes.iter_mut().flatten() {
        p.x -= bounds.x0;
    }
    strokes
}

/// Makes the clean shape look written, no two alike: every stroke moves, turns
/// and swings on its own, then all of them together, and lean with the slant.
fn vary(strokes: &mut [Vec<Point>], slant: f64, rng: &mut Rng) {
    for stroke in strokes.iter_mut() {
        *stroke = by_hand(stroke, rng);
    }
    let Some(b) = around(strokes.iter().flatten().copied()) else {
        return;
    };
    let change =
        Affine::new([1.0, 0.0, -slant, 1.0, 0.0, 0.0]) * turned(b.center(), 4.0, 0.08, rng);
    for p in strokes.iter_mut().flatten() {
        *p = change * *p;
    }
}

/// A turn by up to `degrees` and a change of width and height by up to `size`,
/// around `centre`.
fn turned(centre: Point, degrees: f64, size: f64, rng: &mut Rng) -> Affine {
    let centre = centre.to_vec2();
    Affine::translate(centre)
        * Affine::rotate(rng.around(degrees.to_radians()))
        * Affine::scale_non_uniform(1.0 + rng.around(size), 1.0 + rng.around(size))
        * Affine::translate(-centre)
}

/// One stroke as a hand makes it: a little off its place, longer or shorter,
/// bent, and with round corners.
fn by_hand(stroke: &[Point], rng: &mut Rng) -> Vec<Point> {
    /// How far apart the points are.
    const STEP: f64 = 0.03;
    let length: f64 = stroke.windows(2).map(|w| w[0].distance(w[1])).sum();
    let Some(b) = around(stroke.iter().copied()) else {
        return Vec::new();
    };
    // Small strokes move less, a dot hardly.
    let much = (length / 0.5).min(1.0);
    let place = Vec2::new(rng.around(0.025), rng.around(0.025)) * much;
    let own = Affine::translate(place) * turned(b.center(), 5.0, 0.1, rng);
    let count = (length / STEP).ceil() as usize;
    if count < 3 {
        return stroke.iter().map(|p| own * *p).collect();
    }
    let mut points = evenly(stroke, length, count);
    for _ in 0..5 {
        points = softer(&points);
    }
    // One bow over the whole stroke, across it, and a slow swing. A hand is
    // quick, so it does not tremble, and no corner folds over.
    let last = points.len() - 1;
    let ends = points[last] - points[0];
    let across = if ends.hypot() > 0.3 * length {
        Vec2::new(-ends.y, ends.x) / ends.hypot()
    } else {
        Vec2::from_angle(TAU * rng.uniform())
    };
    let side = if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
    let bow = across * (side * (0.015 + 0.02 * rng.uniform()) * length.min(1.0));
    let swing = Vec2::new(rng.around(0.018), rng.around(0.018)) * much;
    let (waves, start) = (0.6 + 0.5 * length, TAU * rng.uniform());
    let moved = |(i, p): (usize, &Point)| {
        let t = i as f64 / last as f64;
        own * (*p + bow * (PI * t).sin() + swing * (TAU * waves * t + start).sin())
    };
    points.iter().enumerate().map(moved).collect()
}

/// `count` pieces of the same length along `stroke`.
fn evenly(stroke: &[Point], length: f64, count: usize) -> Vec<Point> {
    let mut out = vec![stroke[0]];
    let mut passed = 0.0;
    for w in stroke.windows(2) {
        let piece = w[0].distance(w[1]);
        while out.len() < count {
            let next = length * out.len() as f64 / count as f64;
            if next > passed + piece {
                break;
            }
            out.push(w[0].lerp(w[1], (next - passed) / piece));
        }
        passed += piece;
    }
    out.extend(stroke.last());
    out
}

/// Every point but the ends moves towards the middle of its neighbours.
fn softer(points: &[Point]) -> Vec<Point> {
    let inner = points
        .windows(3)
        .map(|w| w[1].lerp(w[0].midpoint(w[2]), 0.5));
    let ends = (points.first().copied(), points.last().copied());
    ends.0.into_iter().chain(inner).chain(ends.1).collect()
}

/// Gives the letter before `index` the end of its strokes back, which the
/// network makes while it is at `index` already. Only when `index` has most of
/// its ink in strokes of its own.
fn give_back(s: &mut Strokes, index: usize) {
    let count = |stroke: &[(Point, usize)], letter| stroke.iter().filter(|p| p.1 == letter).count();
    let before = |stroke: &[(Point, usize)]| {
        index > 0
            && stroke.last().is_some_and(|p| p.1 == index)
            && count(stroke, index - 1) > count(stroke, index)
    };
    let all: usize = s.0.iter().map(|stroke| count(stroke, index)).sum();
    let theirs = s.0.iter().filter(|stroke| before(stroke));
    let theirs: usize = theirs.map(|stroke| count(stroke, index)).sum();
    if 2 * theirs >= all {
        return;
    }
    for stroke in s.0.iter_mut().filter(|stroke| before(stroke)) {
        for p in stroke.iter_mut().rev().take_while(|p| p.1 == index) {
            p.1 = index - 1;
        }
    }
}

/// Gives the letter `index` the end of its tail back, which the network makes
/// while it is at the next letter already.
fn take_tail(s: &mut Strokes, index: usize) {
    /// What is lower than this is a tail, not the foot of a letter.
    const LOW: f64 = 0.06;
    for stroke in &mut s.0 {
        let own = stroke.iter().rposition(|p| p.1 == index);
        let from = match own {
            Some(last) => last + 1,
            // A piece of its own under the line. A comma starts higher.
            None if stroke.iter().all(|p| p.1 == index + 1 && p.0.y > 2.0 * LOW) => 0,
            None => continue,
        };
        for p in stroke[from..].iter_mut().take_while(|p| p.0.y > LOW) {
            p.1 = index;
        }
    }
}

/// Gives the B that stands in for a sharp s the end of its lower bow back,
/// which the network makes while it is at the next letter already.
fn take_bow(s: &mut Strokes, index: usize) {
    let all = s.0.iter().flatten();
    let own = around(all.filter(|p| p.1 == index).map(|p| p.0));
    let Some(right) = own.map(|b| b.x1) else {
        return;
    };
    for stroke in &mut s.0 {
        let Some(last) = stroke.iter().rposition(|p| p.1 == index) else {
            continue;
        };
        // The bow ends at the stem. A line that goes on to the right is the
        // next letter, joined to the B.
        let rest = &mut stroke[last + 1..];
        let bow = rest.last().is_some_and(|p| p.0.x < right);
        if bow && rest.iter().all(|p| p.1 == index + 1) {
            rest.iter_mut().for_each(|p| p.1 = index);
        }
    }
}

/// Takes the stand-in with the number `index` out of the writing and puts
/// `letter` in its place. The letters after it move to make room.
pub(crate) fn replace(
    s: &mut Strokes,
    index: usize,
    at: &Letter,
    letter: char,
    x_height: f64,
    slant: f64,
    rng: &mut Rng,
) {
    let tail = letter == 'j';
    give_back(s, index);
    if tail {
        take_tail(s, index);
    }
    if matches!(letter, 'ß' | 'ẞ') {
        take_bow(s, index);
    }
    // Strokes that ran through the stand-in end before it and start again
    // after it.
    s.0 = std::mem::take(&mut s.0)
        .iter()
        .flat_map(|stroke| {
            let side = |p: &(Point, usize)| p.1.cmp(&index);
            let pieces = stroke.chunk_by(move |a, b| side(a) == side(b));
            pieces.filter(move |piece| piece.len() >= 2 && piece[0].1 != index)
        })
        .map(<[_]>::to_vec)
        .collect();
    let full = if matches!(letter, 'æ' | 'œ' | 'j') {
        x_height
    } else {
        1.0
    };
    // The stand-in of a j has a tail, so its box says neither how high the
    // letters are nor where they stand.
    let size = if at.clear && !tail {
        at.bounds.height()
    } else {
        full
    };
    let size = size.clamp(0.8 * full, 1.2 * full);
    let mut strokes = shape(letter, rng.uniform() < 0.5);
    vary(&mut strokes, slant, rng);
    // The hook of a j may reach under the letter before.
    let counts = |p: &Point| !tail || p.y < 0.0;
    let own = around(strokes.iter().flatten().copied().filter(counts)).unwrap_or_default();
    // Not on top of the letter before, which may have given it some points.
    let gap = if tail { 0.25 } else { 0.1 } * x_height;
    let before = s.0.iter().flatten().filter(|p| p.1 + 1 == index);
    let left = before
        .map(|p| p.0.x + gap)
        .filter(|x| *x < at.bounds.x1)
        .fold(at.bounds.x0, f64::max);
    let baseline = if tail { 0.0 } else { at.bounds.y1 };
    let put = |p: Point| Point::new(left + (p.x - own.x0) * size, baseline + p.y * size);
    let room = if tail { 0.15 * x_height } else { 0.0 };
    let wider = left + own.width() * size + room - at.bounds.x1;
    for p in s.0.iter_mut().flatten().filter(|p| p.1 > index) {
        p.0.x += wider;
    }
    let numbered = |stroke: Vec<Point>| stroke.into_iter().map(|p| (put(p), index)).collect();
    s.0.extend(strokes.into_iter().map(numbered));
}

type Pair = (f64, f64);

/// Straight lines from point to point.
fn line(points: &[Pair]) -> Vec<Point> {
    points.iter().map(|p| Point::from(*p)).collect()
}

/// A smooth curve through the points (a Catmull-Rom spline).
fn curve(points: &[Pair]) -> Vec<Point> {
    const STEPS: usize = 6;
    let p = line(points);
    let at = |i: isize| p[i.clamp(0, p.len() as isize - 1) as usize].to_vec2();
    let mut out = Vec::with_capacity(p.len() * STEPS);
    for i in 0..p.len() as isize - 1 {
        let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
        for step in 0..STEPS {
            let t = step as f64 / STEPS as f64;
            let v = b * 2.0
                + (c - a) * t
                + (a * 2.0 - b * 5.0 + c * 4.0 - d) * (t * t)
                + (b * 3.0 - a - c * 3.0 + d) * (t * t * t);
            out.push((v * 0.5).to_point());
        }
    }
    out.extend(p.last());
    out
}

fn moved(strokes: Vec<Vec<Point>>, dx: f64, dy: f64) -> Vec<Vec<Point>> {
    let by = Vec2::new(dx, dy);
    let one = |s: Vec<Point>| s.into_iter().map(|p| p + by).collect();
    strokes.into_iter().map(one).collect()
}

fn mirrored(strokes: Vec<Vec<Point>>) -> Vec<Vec<Point>> {
    let wide = strokes.iter().flatten().fold(0.0, |w: f64, p| w.max(p.x));
    let one = |s: Vec<Point>| s.into_iter().map(|p| Point::new(wide - p.x, p.y)).collect();
    strokes.into_iter().map(one).collect()
}

fn twice(stroke: Vec<Point>, apart: f64) -> Vec<Vec<Point>> {
    let second = moved(vec![stroke.clone()], apart, 0.0);
    [vec![stroke], second].concat()
}

/// A dot, as a pen makes it: a very short line.
fn dot(x: f64, y: f64) -> Vec<Point> {
    line(&[(x, y - 0.04), (x + 0.04, y)])
}

/// The strokes of a character. `other` picks the second way to write it,
/// for those that have one.
fn shape(c: char, other: bool) -> Vec<Vec<Point>> {
    let nine = |y: f64| curve(&[(0.06, y), (0.07, y + 0.07), (0.0, y + 0.2)]);
    let six = |y: f64| curve(&[(0.08, y), (0.0, y + 0.11), (0.02, y + 0.2)]);
    let chevron = || line(&[(0.2, -0.6), (0.0, -0.42), (0.2, -0.24)]);
    match c {
        '$' => {
            let s = curve(&[
                (0.5, -0.8),
                (0.28, -0.95),
                (0.05, -0.75),
                (0.27, -0.5),
                (0.5, -0.25),
                (0.27, -0.05),
                (0.0, -0.18),
            ]);
            if other {
                let (top, bottom) = ([(0.29, -1.12), (0.28, -0.9)], [(0.27, -0.1), (0.26, 0.12)]);
                vec![s, line(&top), line(&bottom)]
            } else {
                vec![s, line(&[(0.3, -1.12), (0.25, 0.12)])]
            }
        }
        '€' => {
            let wide = if other { 0.36 } else { 0.31 };
            vec![
                arc(Point::new(0.42, -0.5), wide, 0.5, -50.0, -305.0),
                line(&[(-0.04, -0.6), (0.5, -0.62)]),
                line(&[(-0.04, -0.39), (0.44, -0.41)]),
            ]
        }
        '%' => {
            let (rx, ry) = if other { (0.13, 0.18) } else { (0.15, 0.17) };
            vec![
                arc(Point::new(0.15, -0.8), rx, ry, -60.0, 310.0),
                line(&[(0.68, -1.0), (0.12, 0.0)]),
                arc(Point::new(0.66, -0.19), rx, ry, -60.0, 310.0),
            ]
        }
        '@' => {
            let r = if other { 0.15 } else { 0.18 };
            let mut one = arc(Point::new(0.48, -0.47), r, r + 0.03, -40.0, -320.0);
            one.extend(curve(&[
                (0.67, -0.66),
                (0.67, -0.36),
                (0.76, -0.24),
                (0.9, -0.33),
            ]));
            one.extend(arc(Point::new(0.5, -0.47), 0.46, 0.5, 0.0, -300.0));
            vec![one]
        }
        '#' => {
            let mut all = vec![
                line(&[(0.28, -0.95), (0.16, -0.05)]),
                line(&[(0.56, -0.95), (0.44, -0.05)]),
                line(&[(0.04, -0.66), (0.68, -0.69)]),
                line(&[(0.0, -0.34), (0.64, -0.37)]),
            ];
            if other {
                all.rotate_left(2);
            }
            all
        }
        '&' if other => vec![
            curve(&[
                (0.5, -0.82),
                (0.27, -0.95),
                (0.09, -0.74),
                (0.32, -0.53),
                (0.02, -0.26),
                (0.25, -0.03),
                (0.56, -0.18),
            ]),
            line(&[(0.3, -1.05), (0.28, 0.05)]),
        ],
        '&' => vec![curve(&[
            (0.68, 0.0),
            (0.22, -0.62),
            (0.2, -0.86),
            (0.34, -0.98),
            (0.45, -0.82),
            (0.28, -0.56),
            (0.04, -0.26),
            (0.14, -0.03),
            (0.4, -0.06),
            (0.64, -0.42),
        ])],
        'ß' => {
            let start = if other { (0.0, 0.08) } else { (0.05, 0.0) };
            vec![curve(&[
                start,
                (0.05, -0.6),
                (0.11, -0.9),
                (0.29, -1.0),
                (0.42, -0.84),
                (0.33, -0.64),
                (0.24, -0.53),
                (0.42, -0.4),
                (0.49, -0.18),
                (0.35, -0.01),
                (0.19, -0.06),
            ])]
        }
        'ẞ' => {
            let mut one = line(&[(0.0, 0.0), (0.0, -0.94)]);
            one.extend(curve(&[(0.04, -0.98), (0.3, -1.0), (0.58, -0.98)]));
            one.extend(curve(&[
                (0.32, -0.6),
                (0.54, -0.46),
                (0.6, -0.2),
                (0.42, 0.0),
                (0.2, -0.06),
            ]));
            vec![one]
        }
        // In x heights, as the next two: 1 is an x here.
        'j' => {
            let hook = if other {
                [(0.24, 0.6), (0.06, 0.88), (-0.16, 0.72)]
            } else {
                [(0.27, 0.55), (0.14, 0.86), (-0.08, 0.86)]
            };
            let stem = [(0.3, -1.0), (0.29, -0.3)];
            vec![
                curve(&[&stem[..], &hook[..]].concat()),
                line(&[(0.33, -1.5), (0.38, -1.44)]),
            ]
        }
        'æ' => vec![curve(&[
            (0.52, -0.85),
            (0.28, -0.98),
            (0.03, -0.5),
            (0.2, -0.02),
            (0.46, -0.35),
            (0.6, -0.5),
            (0.95, -0.6),
            (0.82, -0.98),
            (0.58, -0.7),
            (0.6, -0.2),
            (0.82, 0.0),
            (1.08, -0.18),
        ])],
        'œ' => {
            let mut one = arc(Point::new(0.32, -0.49), 0.3, 0.49, -30.0, -360.0);
            one.extend(curve(&[
                (0.75, -0.5),
                (1.05, -0.62),
                (0.9, -0.98),
                (0.66, -0.7),
                (0.68, -0.2),
                (0.92, 0.0),
                (1.18, -0.18),
            ]));
            vec![one]
        }
        'Æ' => vec![
            line(&[(0.88, -1.0), (0.45, -1.0), (0.0, 0.0)]),
            line(&[(0.47, -1.0), (0.48, 0.0), (0.9, -0.01)]),
            line(&[(0.17, -0.4), (0.8, -0.44)]),
        ],
        'Œ' => vec![
            arc(Point::new(0.36, -0.5), 0.35, 0.5, -50.0, -410.0),
            line(&[(1.05, -1.0), (0.66, -0.99), (0.67, 0.0), (1.08, -0.01)]),
            line(&[(0.67, -0.5), (0.98, -0.52)]),
        ],
        '£' => vec![
            curve(&[
                (0.52, -0.82),
                (0.36, -0.98),
                (0.18, -0.8),
                (0.21, -0.45),
                (0.17, -0.12),
                (0.02, 0.0),
                (0.2, -0.06),
                (0.38, 0.0),
                (0.54, -0.1),
            ]),
            line(&[(0.02, -0.46), (0.4, -0.48)]),
        ],
        '°' => {
            let r = if other { 0.1 } else { 0.12 };
            vec![arc(Point::new(0.12, -0.86), r, r + 0.01, -70.0, 300.0)]
        }
        '`' => vec![line(&[(0.0, -1.0), (0.13, -0.8)])],
        '´' => vec![line(&[(0.13, -1.0), (0.0, -0.8)])],
        '^' => vec![line(&[(0.0, -0.72), (0.17, -0.98), (0.34, -0.72)])],
        '~' => vec![curve(&[
            (0.0, -0.38),
            (0.13, -0.51),
            (0.28, -0.44),
            (0.42, -0.37),
            (0.55, -0.5),
        ])],
        '|' => vec![line(&[(0.0, -1.12), (0.0, 0.12)])],
        '\\' => vec![line(&[(0.0, -1.12), (0.42, 0.12)])],
        '*' => [90.0_f64, 30.0, 150.0]
            .iter()
            .map(|a| {
                let v = Vec2::from_angle(a.to_radians()) * 0.18;
                let middle = Point::new(0.18, -0.81);
                vec![middle - v, middle + v]
            })
            .collect(),
        '+' => vec![
            line(&[(0.25, -0.7), (0.25, -0.2)]),
            line(&[(0.0, -0.45), (0.5, -0.46)]),
        ],
        '=' => vec![
            line(&[(0.0, -0.55), (0.48, -0.56)]),
            line(&[(0.0, -0.34), (0.48, -0.35)]),
        ],
        '-' => vec![line(&[(0.0, -0.45), (0.3, -0.46)])],
        '–' => vec![line(&[(0.0, -0.45), (0.58, -0.46)])],
        '—' => vec![line(&[(0.0, -0.45), (0.95, -0.46)])],
        '_' => vec![line(&[(0.0, 0.08), (0.6, 0.08)])],
        '/' => vec![line(&[(0.42, -1.12), (0.0, 0.12)])],
        '<' => vec![line(&[(0.44, -0.72), (0.0, -0.45), (0.44, -0.18)])],
        '[' => vec![line(&[
            (0.24, -1.12),
            (0.02, -1.11),
            (0.0, 0.11),
            (0.22, 0.12),
        ])],
        '(' => vec![curve(&[
            (0.22, -1.12),
            (0.03, -0.75),
            (0.03, -0.25),
            (0.22, 0.12),
        ])],
        '{' => vec![curve(&[
            (0.3, -1.12),
            (0.16, -1.02),
            (0.16, -0.66),
            (0.0, -0.5),
            (0.16, -0.34),
            (0.16, 0.02),
            (0.3, 0.12),
        ])],
        '‹' => vec![chevron()],
        '«' => twice(chevron(), 0.19),
        '>' => mirrored(shape('<', other)),
        ']' => mirrored(shape('[', other)),
        ')' => mirrored(shape('(', other)),
        '}' => mirrored(shape('{', other)),
        '›' => mirrored(shape('‹', other)),
        '»' => mirrored(shape('«', other)),
        '!' => vec![line(&[(0.07, -1.0), (0.03, -0.28)]), dot(0.0, 0.0)],
        '?' => vec![
            curve(&[
                (0.0, -0.8),
                (0.12, -0.97),
                (0.33, -0.92),
                (0.35, -0.7),
                (0.2, -0.5),
                (0.16, -0.28),
            ]),
            dot(0.13, 0.0),
        ],
        // Turned around and lowered.
        '¿' | '¡' => {
            let upright = shape(if c == '¿' { '?' } else { '!' }, other);
            let wide = upright.iter().flatten().fold(0.0, |w: f64, p| w.max(p.x));
            let one = |s: &Vec<Point>| {
                let turned = s.iter().map(|p| Point::new(wide - p.x, -0.7 - p.y));
                turned.collect()
            };
            upright.iter().map(one).collect()
        }
        '.' => vec![dot(0.0, 0.0)],
        '·' => vec![dot(0.0, -0.35)],
        '…' => vec![dot(0.0, 0.0), dot(0.22, 0.0), dot(0.44, 0.0)],
        ':' => vec![dot(0.02, -0.38), dot(0.0, 0.0)],
        ',' => vec![nine(-0.05)],
        ';' => vec![dot(0.03, -0.38), nine(-0.05)],
        '‚' => vec![nine(-0.05)],
        '„' => twice(nine(-0.05), 0.15),
        '”' => twice(nine(-1.0), 0.15),
        '“' => twice(six(-1.0), 0.15),
        '‘' => vec![six(-1.0)],
        '\'' => vec![line(&[(0.04, -1.0), (0.02, -0.75)])],
        '"' => twice(line(&[(0.04, -1.0), (0.02, -0.75)]), 0.14),
        // `letters::how` names no other sign.
        _ => vec![dot(0.0, 0.0)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::marks::find_letter;

    const ALL: &str = "$€%@#*+/=_[]{}<>¿¡„“”‚‘«»‹›–—…·`~^|\\´°£.,;:!?'\"-()&";

    /// How far a sign may reach, up from the baseline.
    fn reach(c: char) -> (f64, f64) {
        match c {
            '$' | '(' | ')' | '[' | ']' | '{' | '}' | '/' | '\\' | '|' => (-0.12, 1.12),
            '€' | '£' | '%' | '@' | '#' | '!' | '?' => (0.0, 1.0),
            '&' => (-0.05, 1.05),
            '~' | '+' | '=' | '<' | '>' | '-' | '–' | '—' | '«' | '»' | '‹' | '›' => {
                (0.1, 0.8)
            }
            '*' | '“' | '”' | '‘' | '\'' | '"' | '`' | '´' | '^' | '°' => (0.55, 1.0),
            '„' | '‚' | ',' | ';' => (-0.15, 0.5),
            '.' | '…' | ':' => (0.0, 0.5),
            '·' => (0.2, 0.5),
            '_' => (-0.08, -0.08),
            '¿' | '¡' => (-0.3, 0.7),
            c => panic!("{c}"),
        }
    }

    #[test]
    fn every_sign_draws_something_sane() {
        for c in ALL.chars() {
            for seed in 0..20 {
                let s = sign(c, 0.1, &mut Rng::new(seed));
                assert!((1..=6).contains(&s.len()), "{c}");
                assert!(s.iter().all(|s| s.len() >= 2), "{c}");
                let b = around(s.iter().flatten().copied()).unwrap();
                assert!(b.is_finite() && b.x0.abs() < 1e-9 && b.x1 <= 1.6, "{c}");
                let (low, high) = reach(c);
                assert!(-b.y1 > low - 0.2 && -b.y0 < high + 0.2, "{c} {b:?}");
            }
        }
    }

    #[test]
    fn two_seeds_differ() {
        for c in ALL.chars() {
            let (a, b) = (
                sign(c, 0.0, &mut Rng::new(1)),
                sign(c, 0.0, &mut Rng::new(2)),
            );
            assert_ne!(a, b, "{c}");
        }
    }

    /// How far the points of a stroke are from the line between its ends.
    fn bend(stroke: &[Point]) -> f64 {
        let (a, b) = (stroke[0], stroke[stroke.len() - 1]);
        let along = (b - a).normalize();
        let off = stroke.iter().map(|p| (*p - a).cross(along).abs());
        off.fold(0.0, f64::max)
    }

    #[test]
    fn no_line_is_drawn_with_a_ruler() {
        for c in "/\\|+=_–—#*".chars() {
            let bends: Vec<f64> = (0..20)
                .flat_map(|seed| sign(c, 0.0, &mut Rng::new(seed)))
                .map(|s| bend(&s))
                .collect();
            let mean = bends.iter().sum::<f64>() / bends.len() as f64;
            assert!(mean > 0.005, "{c} {mean}");
            assert!(bends.iter().all(|b| *b < 0.09), "{c} {bends:?}");
        }
    }

    #[test]
    fn strokes_of_a_sign_move_on_their_own() {
        // The two lines of an equals sign are not parallel.
        let angle = |s: &[Point]| (s[s.len() - 1] - s[0]).angle();
        let apart = (0..20).map(|seed| {
            let s = sign('=', 0.0, &mut Rng::new(seed));
            (angle(&s[0]) - angle(&s[1])).abs().to_degrees()
        });
        let apart: Vec<f64> = apart.collect();
        assert!(apart.iter().sum::<f64>() / 20.0 > 1.5, "{apart:?}");
        assert!(apart.iter().all(|a| *a < 20.0), "{apart:?}");
    }

    #[test]
    fn corners_are_soft() {
        for c in "[]<>‹›^".chars() {
            for seed in 0..10 {
                for s in sign(c, 0.0, &mut Rng::new(seed)) {
                    let steps: Vec<Vec2> = s.windows(2).map(|w| w[1] - w[0]).collect();
                    let turn = |w: &[Vec2]| w[0].cross(w[1]).atan2(w[0].dot(w[1])).abs();
                    let most = steps.windows(2).map(turn).fold(0.0, f64::max);
                    assert!(most < 1.0, "{c} {most}");
                }
            }
        }
    }

    #[test]
    fn pairs_open_and_close() {
        for (open, close) in ["()", "[]", "{}", "<>", "«»", "‹›"].map(|p| {
            let mut c = p.chars();
            (c.next().unwrap(), c.next().unwrap())
        }) {
            let (a, b) = (shape(open, false), shape(close, false));
            let xs = |s: &[Vec<Point>]| -> Vec<f64> { s.iter().flatten().map(|p| p.x).collect() };
            let wide = xs(&a).into_iter().fold(0.0, f64::max);
            for (a, b) in xs(&a).iter().zip(xs(&b)) {
                assert!((wide - a - b).abs() < 1e-9, "{open}{close}");
            }
        }
    }

    #[test]
    fn low_and_high_quotes_differ() {
        let b = |c| around(shape(c, false).into_iter().flatten()).unwrap();
        assert!(-b('„').y0 < 0.3 && -b('‚').y0 < 0.3);
        assert!(-b('“').y1 > 0.6 && -b('”').y1 > 0.6 && -b('‘').y1 > 0.6);
        assert_ne!(shape('“', false), shape('”', false));
    }

    #[test]
    fn an_upright_bar_is_no_slash() {
        for seed in 0..40 {
            let s = sign('|', 0.4, &mut Rng::new(seed));
            let bar = &s[0];
            let across = bar[bar.len() - 1] - bar[0];
            assert!((across.x / across.y).abs() < 0.2, "{across:?}");
        }
    }

    #[test]
    fn slant_leans_to_the_right() {
        let top = |slant| {
            let s = sign('/', slant, &mut Rng::new(1));
            around(s.iter().flatten().copied()).unwrap().width()
        };
        assert!(top(0.4) > top(0.0) + 0.2);
    }

    #[test]
    fn replace_takes_only_its_letter() {
        // Three letters in one stroke, as joined writing has them.
        let zigzag = (0..30).map(|i| {
            let y = if i % 2 == 0 { 0.0 } else { -1.0 };
            (Point::new(f64::from(i) * 0.05, y), i as usize / 10)
        });
        for letter in "ßẞæÆœŒ".chars() {
            let mut s = Strokes(vec![zigzag.clone().collect()]);
            let before = s.clone();
            let at = find_letter(&s, 1, None, 0.5);
            replace(&mut s, 1, &at, letter, 0.5, 0.0, &mut Rng::new(3));
            let of = |s: &Strokes, i: usize| -> Vec<Point> {
                let all = s.0.iter().flatten();
                all.filter(|p| p.1 == i).map(|p| p.0).collect()
            };
            assert_eq!(of(&s, 0), of(&before, 0), "{letter}");
            // The letter after it only moved sideways.
            let (old, new) = (of(&before, 2), of(&s, 2));
            let moved = new[0].x - old[0].x;
            assert_eq!(old.len(), new.len());
            for (a, b) in old.iter().zip(&new) {
                assert!((b.x - a.x - moved).abs() < 1e-9 && a.y == b.y, "{letter}");
            }
            let own = around(of(&s, 1)).unwrap();
            assert!(own.x0 > 0.4 && own.x1 < new[0].x + 0.05, "{letter} {own:?}");
            assert!(own.y1.abs() < 0.15, "{letter} {own:?}");
            // None of the old zigzag is left in it, and no stroke runs through it.
            assert!(of(&s, 1).iter().all(|p| !of(&before, 1).contains(p)));
            let one = |s: &Vec<(Point, usize)>| s.iter().all(|p| p.1 == s[0].1);
            assert!(s.0.iter().all(|s| s.len() >= 2 && one(s)));
        }
    }

    #[test]
    fn a_drawn_j_hangs_below_the_line() {
        // o, a g with its tail, o.
        let letter = |x: f64, low: f64, i| -> Vec<(Point, usize)> {
            let point = |k: i32| {
                (
                    Point::new(x + 0.04 * f64::from(k), if k % 2 == 0 { low } else { -0.5 }),
                    i,
                )
            };
            (0..10).map(point).collect()
        };
        for seed in 0..20 {
            let mut s = Strokes(vec![
                letter(0.0, 0.0, 0),
                letter(0.5, 0.4, 1),
                letter(1.0, 0.0, 2),
            ]);
            let at = find_letter(&s, 1, None, 0.5);
            replace(&mut s, 1, &at, 'j', 0.5, 0.0, &mut Rng::new(seed));
            let of = |i: usize| -> Vec<Point> {
                s.0.iter()
                    .flatten()
                    .filter(|p| p.1 == i)
                    .map(|p| p.0)
                    .collect()
            };
            let b = around(of(1)).unwrap();
            assert!(
                b.y1 > 0.2 && b.y1 < 0.55 && b.y0 < -0.6 && b.y0 > -1.0,
                "{b:?}"
            );
            // Only its hook may reach under the letter before.
            let stem = around(of(1).into_iter().filter(|p| p.y < 0.0)).unwrap();
            let (before, after) = (around(of(0)).unwrap(), around(of(2)).unwrap());
            assert!(before.x1 < stem.x0 && stem.x1 < after.x0, "{stem:?}");
            assert!(after.x0 - before.x1 < 0.5);
        }
    }

    #[test]
    fn the_letter_before_keeps_its_end() {
        // An a whose last line down counts for the g after it already.
        let zigzag = |x: f64, k: i32, i| {
            let y = if k % 2 == 0 { -0.5 } else { 0.0 };
            (Point::new(x + 0.03 * f64::from(k), y), i)
        };
        let a: Vec<_> = (0..14)
            .map(|k| zigzag(0.0, k, usize::from(k >= 10)))
            .collect();
        let g: Vec<_> = (0..12).map(|k| zigzag(0.6, k, 1)).collect();
        for letter in ['j', 'æ', 'ß'] {
            let mut s = Strokes(vec![a.clone(), g.clone()]);
            let at = find_letter(&s, 1, None, 0.5);
            replace(&mut s, 1, &at, letter, 0.5, 0.0, &mut Rng::new(1));
            let kept: Vec<Point> = s.0[0].iter().map(|p| p.0).collect();
            assert_eq!(kept, a.iter().map(|p| p.0).collect::<Vec<_>>(), "{letter}");
            let drawn = s.0[1..].iter().flatten().filter(|p| p.0.y < 0.0);
            let left = drawn.map(|p| p.0.x).fold(f64::MAX, f64::min);
            assert!(left > 0.39 + 0.04, "{letter} {left}");
        }
    }

    #[test]
    fn nothing_of_the_tail_stays_under_a_drawn_j() {
        // The network is at the next letter (2) while it ends the tail of the
        // g (1), and goes on to that letter.
        let g = |k: i32| {
            (
                Point::new(
                    0.5 + 0.03 * f64::from(k),
                    if k % 2 == 0 { -0.5 } else { 0.0 },
                ),
                1,
            )
        };
        let tail = [(0.8, 0.2, 1), (0.7, 0.45, 1), (0.6, 0.4, 2), (0.55, 0.3, 2)];
        let next = [
            (0.95, -0.1, 2),
            (1.0, -0.5, 2),
            (1.05, 0.0, 2),
            (1.1, -0.5, 2),
        ];
        let points = |all: &[(f64, f64, usize)]| -> Vec<(Point, usize)> {
            all.iter()
                .map(|(x, y, i)| (Point::new(*x, *y), *i))
                .collect()
        };
        let body: Vec<(Point, usize)> = (0..10).map(g).collect();
        let joined = Strokes(vec![[body.clone(), points(&tail), points(&next)].concat()]);
        // The end of the tail as a stroke of its own.
        let apart = Strokes(vec![
            [body, points(&tail[..2])].concat(),
            points(&tail[2..]),
            points(&next),
        ]);
        for mut s in [joined, apart] {
            let at = find_letter(&s, 1, None, 0.5);
            replace(&mut s, 1, &at, 'j', 0.5, 0.0, &mut Rng::new(1));
            let after: Vec<Point> =
                s.0.iter()
                    .flatten()
                    .filter(|p| p.1 == 2)
                    .map(|p| p.0)
                    .collect();
            assert_eq!(after.len(), 4, "{after:?}");
            assert!(after.iter().all(|p| p.y <= 0.0));
        }
    }

    #[test]
    fn nothing_of_the_b_stays_under_a_sharp_s() {
        // The network is at the next letter (2) while it ends the lower bow of
        // the B (1).
        let points = |all: &[(f64, f64)], i| -> Vec<(Point, usize)> {
            all.iter().map(|(x, y)| (Point::new(*x, *y), i)).collect()
        };
        let stem = points(&[(0.5, -1.0), (0.5, -0.7), (0.5, -0.3), (0.5, 0.0)], 1);
        let upper = [(0.5, -1.0), (0.8, -0.8), (0.7, -0.6), (0.55, -0.5)];
        let lower = [(0.8, -0.3), (0.7, -0.05), (0.45, 0.02)];
        let next = [(1.0, -0.2), (1.2, -0.4), (1.0, -0.3), (1.2, 0.0)];
        let after = |strokes: Vec<Vec<(Point, usize)>>| -> usize {
            let mut s = Strokes(strokes);
            let at = find_letter(&s, 1, None, 0.5);
            replace(&mut s, 1, &at, 'ß', 0.5, 0.0, &mut Rng::new(1));
            s.0.iter().flatten().filter(|p| p.1 == 2).count()
        };
        let bows = [points(&upper, 1), points(&lower, 2)].concat();
        let apart = vec![stem.clone(), bows, points(&next, 2)];
        assert_eq!(after(apart), next.len());
        // The next letter is joined to the B: it stays whole.
        let both = [&upper[..], &lower[..2]].concat();
        let joined = vec![stem, [points(&both, 1), points(&next, 2)].concat()];
        assert_eq!(after(joined), next.len());
    }

    #[test]
    fn replace_leaves_other_strokes_joined() {
        // Five joined letters, then a full stop whose two points have
        // different letters.
        let joined = |i: usize| {
            let y = if i.is_multiple_of(2) { 0.0 } else { -0.5 };
            (Point::new(i as f64 * 0.05, y), i / 6)
        };
        let stop = vec![(Point::new(1.6, 0.0), 4), (Point::new(1.62, 0.0), 5)];
        let old = Strokes(vec![(0..30).map(joined).collect(), stop.clone()]);
        let own = shape('ß', true).len().max(shape('ß', false).len());
        for index in [0, 2, 4] {
            let mut s = old.clone();
            let at = find_letter(&s, index, None, 0.5);
            replace(&mut s, index, &at, 'ß', 0.5, 0.0, &mut Rng::new(1));
            let others: Vec<Vec<usize>> =
                s.0.iter()
                    .filter(|s| s[0].1 != index)
                    .map(|s| s.iter().map(|p| p.1).collect())
                    .collect();
            let joined = |from: usize, to: usize| (from * 6..to * 6).map(|i| i / 6).collect();
            let expected: Vec<Vec<usize>> = match index {
                0 => vec![joined(1, 5), vec![4, 5]],
                2 => vec![joined(0, 2), joined(3, 5), vec![4, 5]],
                _ => vec![joined(0, 4)],
            };
            assert_eq!(others, expected, "{index}");
            assert!(s.0.len() <= expected.len() + own);
        }
    }

    #[test]
    fn a_letter_is_not_put_on_the_one_before() {
        // Some points of the stand-in are under the letter before it.
        let line = |from: f64, i| -> Vec<(Point, usize)> {
            let point = |k: i32| {
                let y = if k % 2 == 0 { 0.0 } else { -0.5 };
                (Point::new(from + f64::from(k) * 0.04, y), i)
            };
            (0..10).map(point).collect()
        };
        let mut s = Strokes(vec![line(0.0, 0), line(0.5, 1), line(1.0, 2)]);
        s.0[1].insert(0, (Point::new(0.1, 0.0), 1));
        let at = find_letter(&s, 1, None, 0.5);
        replace(&mut s, 1, &at, 'œ', 0.5, 0.0, &mut Rng::new(1));
        let of = |i: usize| {
            let all = s.0.iter().flatten();
            around(all.filter(|p| p.1 == i).map(|p| p.0)).unwrap()
        };
        assert!(of(1).x0 > of(0).x1 && of(2).x0 > of(1).x1, "{:?}", of(1));
    }
}
