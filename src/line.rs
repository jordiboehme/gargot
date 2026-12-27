//! Writing a whole line: every part is written several times, the best try
//! is taken, gets its marks, and all parts are put next to each other.

use std::sync::atomic::AtomicBool;

use kurbo::{Affine, Point, Rect, Vec2};

use crate::capitals::write_capitals;
use crate::control::Control;
use crate::letters::{Extra, Part, clean, how, marked, parts};
use crate::marks::{Letter, add_mark, around, find_letter, remove_dots};
use crate::model::Model;
use crate::net::Rng;
use crate::phrase::{self, Piece, Strokes, foot};
use crate::rounds::{TRIES, Work, in_rounds};
use crate::signs::{replace, sign};

/// The longest line that is written.
pub const MAX_LINE_CHARS: usize = 200;

/// How many tries a round has. A round is always whole, so the number of
/// threads changes nothing.
const ROUND: usize = 4;
/// The same for one letter of a word in capitals: most tries pass.
const LETTER_ROUND: usize = 2;

/// Gaps in cap heights: between two parts, at a space, and inside a word
/// that was too long for one part.
const GAP: f64 = 0.12;
const SPACE: f64 = 0.75;
const SPLIT: f64 = 0.05;
/// Between two letters of a word in capitals.
const BLOCK: f64 = 0.16;

/// A steeper line through the letters' feet is not a slope of the writing.
const STEEPEST: f64 = 0.15;

/// A foot this far below the line of the letters around it is a tail.
const TAIL: f64 = 0.2;

/// A written line.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct WrittenLine {
    /// The pen strokes as x, y. A capital letter is 1.0 high, the letters
    /// stand on y = 0, y goes down and the ink starts at x = 0.
    pub strokes: Vec<Vec<[f64; 2]>>,
    /// No try could be read well; this is the best one.
    pub hard_to_read: bool,
    /// The characters whose mark or shape was placed by estimate, each once.
    pub unsure: Vec<char>,
}

/// Why a line was not written.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum WriteError {
    /// [`Control::cancel`] was called.
    #[error("the writing was cancelled")]
    Cancelled,
    /// These characters are not known, each once; see [`unsupported`](crate::unsupported).
    #[error("these characters cannot be written: {}", named(.0))]
    Unsupported(Vec<char>),
    /// The line has this many characters, more than [`MAX_LINE_CHARS`].
    #[error("the line has {0} characters, at most {MAX_LINE_CHARS} can be written")]
    TooLong(usize),
}

/// The characters one after another; one that cannot be seen by its number.
fn named(characters: &[char]) -> String {
    let hidden = |c: char| c.is_control() || c.escape_debug().to_string().starts_with("\\u");
    let mut out = String::new();
    let mut after_number = false;
    for c in characters {
        if hidden(*c) || after_number {
            out.push(' ');
        }
        after_number = hidden(*c);
        if after_number {
            out.push_str(&format!("U+{:04X}", u32::from(*c)));
        } else {
            out.push(*c);
        }
    }
    out.trim_start().to_owned()
}

/// How a line is written. [`Options::default`] is a good start.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    neatness: f64,
    seed: u64,
    threads: Option<usize>,
}

impl Default for Options {
    /// Neatness 0.5, seed 0, all cores.
    fn default() -> Self {
        Options {
            neatness: 0.5,
            seed: 0,
            threads: None,
        }
    }
}

impl Options {
    /// How careful the hand is, from 0.0 (wild) to 1.0 (neat). A value
    /// outside is clamped and NaN is 0.5.
    #[must_use]
    pub fn neatness(mut self, neatness: f64) -> Self {
        self.neatness = neatness;
        self
    }

    /// Another seed gives another try of the same words. The same one gives
    /// the same strokes, but only on the same computer and with the same
    /// version of this crate: keep the strokes, not the seed.
    #[must_use]
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// About how many threads work at the same time, at least 1. Without it
    /// one per core. A server that has other things to do takes 1. The
    /// number changes the time, never the strokes.
    #[must_use]
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads.max(1));
        self
    }
}

impl Model {
    /// Writes one line of text by hand. `control` tells another thread how
    /// far it is, and stops it. It can take seconds, so call it away from
    /// a window or an async task. One model can write several lines at once.
    ///
    /// ```no_run
    /// use gargot::{Control, Model, Options};
    ///
    /// let model = Model::from_bytes(&std::fs::read("ductus-base-1.fchw")?)?;
    /// let options = Options::default().neatness(0.7).seed(7);
    /// let line = model.write("Grüße aus Köln", &options, &Control::new())?;
    /// for stroke in &line.strokes {
    ///     println!("pen down at {:?}, up at {:?}", stroke[0], stroke[stroke.len() - 1]);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn write(
        &self,
        line: &str,
        options: &Options,
        control: &Control,
    ) -> Result<WrittenLine, WriteError> {
        let threads = options
            .threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
        write_with(self, line, options.neatness, options.seed, control, threads).map(|w| w.0)
    }
}

/// How many characters of `line` count towards [`MAX_LINE_CHARS`]: spaces at
/// the ends and characters nobody can see do not.
pub fn line_length(line: &str) -> usize {
    clean(line).chars().count()
}

/// How many tries a line took, and how many of them passed.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Counts {
    pub tries: usize,
    pub passed: usize,
}

pub(crate) fn write_with(
    m: &Model,
    line: &str,
    neatness: f64,
    seed: u64,
    control: &Control,
    threads: usize,
) -> Result<(WrittenLine, Counts), WriteError> {
    let line = clean(line);
    let unknown = unknown(m, &line);
    if !unknown.is_empty() {
        return Err(WriteError::Unsupported(unknown));
    }
    let length = line.chars().count();
    if length > MAX_LINE_CHARS {
        return Err(WriteError::TooLong(length));
    }
    let neatness = if neatness.is_nan() { 0.5 } else { neatness };
    let bias = (0.3 + 2.0 * neatness.clamp(0.0, 1.0)) as f32;

    let parts = parts(&line);
    let mut out = WrittenLine::default();
    let mut counts = Counts::default();
    let written = write_parts(m, &parts, bias, seed, control, threads);
    let written = written.ok_or(WriteError::Cancelled)?;
    for one in written.iter().flatten() {
        out.hard_to_read |= one.hard_to_read;
        counts.tries += one.counts.tries;
        counts.passed += one.counts.passed;
        for c in &one.unsure {
            if !out.unsure.contains(c) {
                out.unsure.push(*c);
            }
        }
    }

    // Where the ink so far ends; `None` before the first.
    let mut end: Option<f64> = None;
    let mut gap = 0.0;
    for (i, part) in parts.iter().enumerate() {
        let strokes: Vec<Vec<Point>> = match (part, &written[i]) {
            (Part::Sign(c), _) => {
                let lean = lean_near(&parts, &written, i);
                let mut rng = Rng::new(Rng::derive(seed, i as u64));
                sign(*c, lean, &mut rng)
            }
            (_, Some(one)) => {
                let points = |s: &Vec<(Point, usize)>| s.iter().map(|p| p.0).collect();
                one.strokes.0.iter().map(points).collect()
            }
            (_, None) => {
                gap = SPACE;
                continue;
            }
        };
        let Some(bounds) = around(strokes.iter().flatten().copied()) else {
            continue;
        };
        if i > 0 && matches!((&parts[i - 1], part), (Part::Net { .. }, Part::Net { .. })) {
            gap = SPLIT;
        }
        if i > 0
            && matches!(
                (&parts[i - 1], part),
                (Part::Capital { .. }, Part::Capital { .. })
            )
        {
            gap = BLOCK;
        }
        let shift = end.map_or(0.0, |end| end + gap) - bounds.x0;
        let place = |s: Vec<Point>| s.into_iter().map(|p| [p.x + shift, p.y]).collect();
        out.strokes.extend(strokes.into_iter().map(place));
        end = Some(bounds.x1 + shift);
        gap = GAP;
    }
    control.finish();
    Ok((out, counts))
}

/// The characters of `line` that `m` cannot write, each once.
fn unknown(m: &Model, line: &str) -> Vec<char> {
    let mut out = Vec::new();
    for c in line.chars() {
        let known = how(c).is_some_and(|how| {
            how.sent()
                .is_none_or(|sent| sent == ' ' || m.alphabet().contains(&sent))
        });
        if !known && !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

/// The lean of the writing next to the part `i`.
fn lean_near(parts: &[Part], written: &[Option<Written>], i: usize) -> f64 {
    let lean = |i: usize| written[i].as_ref().map(|w| w.slant);
    let before = (0..i).rev().find(|k| parts[*k].is_written());
    let after = (i + 1..parts.len()).find(|k| parts[*k].is_written());
    match (before.and_then(lean), after.and_then(lean)) {
        (Some(a), Some(b)) => a.midpoint(b),
        (a, b) => a.or(b).unwrap_or(0.0),
    }
}

/// A part the network wrote, with its marks, in cap heights on y = 0.
struct Written {
    strokes: Strokes,
    slant: f64,
    hard_to_read: bool,
    unsure: Vec<char>,
    counts: Counts,
}

/// One try at a part.
struct Try {
    strokes: Strokes,
    /// The letters with an extra, in the order of `extra`.
    letters: Vec<Letter>,
    score: f32,
    stray_dot: bool,
}

impl Try {
    fn unclear(&self) -> usize {
        self.letters.iter().filter(|l| !l.clear).count()
    }

    fn passes(&self, limit: f32) -> bool {
        self.score < limit && self.unclear() == 0 && !self.stray_dot
    }

    /// Lower is better. A mark in the wrong place or a dot too many is worse
    /// than a letter that is hard to read.
    fn cost(&self) -> f32 {
        self.score + self.unclear() as f32 + f32::from(u8::from(self.stray_dot))
    }
}

/// Tries every part the network writes, on up to `threads` threads, and takes
/// the best try of each. The other parts are `None`. All is `None` when
/// `control` was cancelled meanwhile.
fn write_parts(
    m: &Model,
    parts: &[Part],
    bias: f32,
    seed: u64,
    control: &Control,
    threads: usize,
) -> Option<Vec<Option<Written>>> {
    let own: Vec<usize> = (0..parts.len())
        .filter(|i| parts[*i].is_written())
        .collect();
    let work: Vec<Work> = own
        .iter()
        .map(|i| Work {
            seed: Rng::derive(seed, *i as u64),
            round: match parts[*i] {
                Part::Capital { .. } => LETTER_ROUND,
                _ => ROUND,
            },
        })
        .collect();
    let write = |i: usize, seeds: &[u64]| match &parts[own[i]] {
        Part::Net { text, extra } => {
            let letters: Vec<char> = text.chars().collect();
            try_part(m, &letters, extra, bias, seeds, &control.stop)
        }
        Part::Capital { letter, extra } => {
            try_letter(m, *letter, extra, bias, seeds, &control.stop)
        }
        Part::Sign(_) | Part::Space => Some(Vec::new()),
    };
    let passes = |t: &Try| t.passes(m.pass());
    let tries = in_rounds(&work, threads, control, &passes, &write)?;
    let mut out: Vec<Option<Written>> = parts.iter().map(|_| None).collect();
    for ((i, work), tries) in own.iter().zip(&work).zip(tries) {
        out[*i] = match &parts[*i] {
            Part::Net { text, extra } => {
                let letters: Vec<char> = text.chars().collect();
                take_best(m, &letters, extra, work.seed, tries)
            }
            Part::Capital { letter, extra } => take_best(m, &[*letter], extra, work.seed, tries),
            Part::Sign(_) | Part::Space => None,
        };
    }
    Some(out)
}

/// Tries at one letter of a word in capitals, side by side.
fn try_letter(
    m: &Model,
    letter: char,
    extra: &[(usize, Extra)],
    bias: f32,
    seeds: &[u64],
    cancel: &AtomicBool,
) -> Option<Vec<Try>> {
    let all = write_capitals(m, letter, cap_height(m), bias, seeds, cancel)?;
    let all = all.into_iter().map(|(strokes, score)| {
        let bounds = around(strokes.0.iter().flatten().map(|p| p.0)).unwrap_or_default();
        let at = Letter {
            bounds,
            clear: score < m.pass(),
        };
        Try {
            letters: extra.iter().map(|_| at).collect(),
            strokes,
            score,
            stray_dot: false,
        }
    });
    Some(all.collect())
}

/// Takes the best of the tries and adds the marks. `None` when there is none.
fn take_best(
    m: &Model,
    letters: &[char],
    extra: &[(usize, Extra)],
    seed: u64,
    tries: Vec<Try>,
) -> Option<Written> {
    let counts = Counts {
        tries: tries.len(),
        passed: tries.iter().filter(|t| t.passes(m.pass())).count(),
    };
    // A pass costs less than the model's limit and anything else not less, as
    // the limit is at most 1. The first of equals is taken.
    let best = tries
        .into_iter()
        .reduce(|best, one| if one.cost() < best.cost() { one } else { best });
    let Try {
        mut strokes,
        letters: found,
        score,
        stray_dot,
    } = best?;
    let slant = slant(&strokes);
    let x_height = x_height(m);
    let mut rng = Rng::new(Rng::derive(seed, TRIES as u64));
    let mut unsure = Vec::new();
    // Before any mark is there, as the dots of an ö look the same.
    let losing: Vec<(usize, Letter)> = extra
        .iter()
        .zip(&found)
        .filter(|((i, _), _)| matches!(letters[*i], 'i' | 'j'))
        .map(|((i, _), at)| (*i, *at))
        .collect();
    remove_dots(&mut strokes, letters, &losing, x_height);
    // From the last to the first, as a wide letter moves those after it.
    for ((index, extra), at) in extra.iter().zip(&found).rev() {
        let base = letters[*index];
        let c = match extra {
            Extra::Mark(mark) => {
                add_mark(&mut strokes, *index, base, at, *mark, x_height, &mut rng);
                marked(base, *mark)
            }
            Extra::Special(c) => {
                replace(&mut strokes, *index, at, *c, x_height, slant, &mut rng);
                Some(*c)
            }
        };
        if !at.clear {
            unsure.extend(c);
        }
    }
    unsure.reverse();
    Some(Written {
        strokes,
        slant,
        hard_to_read: score >= m.pass() || stray_dot,
        unsure,
        counts,
    })
}

/// Tries at a part, side by side.
fn try_part(
    m: &Model,
    letters: &[char],
    extra: &[(usize, Extra)],
    bias: f32,
    seeds: &[u64],
    cancel: &AtomicBool,
) -> Option<Vec<Try>> {
    // `unknown` made sure that each has a number.
    let number = |c: &char| m.alphabet().iter().position(|a| a == c);
    let text: Vec<usize> = letters.iter().filter_map(number).collect();
    let pieces = phrase::write_many(m, &vec![&text[..]; seeds.len()], bias, seeds, cancel)?;
    let tries = pieces.into_iter().map(|p| judge(m, letters, extra, p));
    Some(tries.collect())
}

/// Puts a piece on the line and finds its letters.
fn judge(m: &Model, letters: &[char], extra: &[(usize, Extra)], mut piece: Piece) -> Try {
    let size = Affine::scale(1.0 / cap_height(m));
    piece.strokes.map(size);
    let beside: Vec<Point> = piece.beside.iter().map(|p| size * *p).collect();
    let to = baseline(&piece.strokes, letters, &beside);
    piece.strokes.map(to);
    let read_at = |i: usize| piece.read_at.get(i).map(|p| to * (size * *p));
    let find = |i: usize| find_letter(&piece.strokes, i, read_at(i), x_height(m));
    let found = extra
        .iter()
        .map(|(i, extra)| {
            let mut letter = find(*i).on_the_line(&piece.strokes, letters[*i], x_height(m));
            if matches!(extra, Extra::Special(_)) {
                letter.clear &= neighbours_clear(&piece.strokes, letters, *i, x_height(m));
            }
            letter
        })
        .collect();
    // A pen that only touched the paper left a dot.
    for stroke in &mut piece.strokes.0 {
        if let [(p, letter)] = stroke[..] {
            stroke.push((p + Vec2::new(0.03, 0.03), letter));
        }
    }
    Try {
        stray_dot: has_stray_dot(&piece.strokes, letters),
        letters: found,
        strokes: piece.strokes,
        score: piece.score,
    }
}

/// Whether the letters next to `i` are whole. Ink of theirs that was taken
/// for a stand-in goes away with it.
fn neighbours_clear(s: &Strokes, letters: &[char], i: usize, x_height: f64) -> bool {
    [i.checked_sub(1), Some(i + 1)]
        .into_iter()
        .flatten()
        .filter(|k| letters.get(*k).is_some_and(char::is_ascii_alphanumeric))
        .all(|k| find_letter(s, k, None, x_height).clear)
}

/// Whether there is a dot that no letter asked for, away from other ink.
fn has_stray_dot(s: &Strokes, text: &[char]) -> bool {
    /// The largest dot, and how close to other ink nobody sees it.
    const DOT: f64 = 0.12;
    const HIDDEN: f64 = 0.1;
    let boxes: Vec<Option<Rect>> =
        s.0.iter()
            .map(|stroke| around(stroke.iter().map(|p| p.0)))
            .collect();
    let dotted = |i: usize| text.get(i).is_some_and(|c| !c.is_ascii_alphanumeric());
    let dotted = |i: usize| dotted(i) || matches!(text.get(i), Some('i' | 'j'));
    s.0.iter().zip(&boxes).enumerate().any(|(n, (stroke, b))| {
        let Some(b) = b.filter(|b| b.width().max(b.height()) <= DOT) else {
            return false;
        };
        // The network may be one letter ahead of the pen.
        let asked = stroke
            .iter()
            .any(|p| dotted(p.1) || p.1.checked_sub(1).is_some_and(dotted));
        let near = b.inflate(HIDDEN, HIDDEN);
        let others = boxes.iter().enumerate().filter(|(k, _)| *k != n);
        !asked && !others.filter_map(|(_, b)| *b).any(|b| near.overlaps(b))
    })
}

/// The height of a capital in the model's units.
fn cap_height(m: &Model) -> f64 {
    let height = m.header().cap_height;
    // A model that was not measured yet.
    if height > 0.0 { height } else { 1.0 }
}

/// The height of an x in cap heights.
fn x_height(m: &Model) -> f64 {
    let height = m.header().x_height;
    if height > 0.0 {
        height / cap_height(m)
    } else {
        0.5
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// What brings the feet of the letters to y = 0: a shear along the line
/// through them and a move. `beside` are the feet of the letters the text was
/// written between: they tell a foot from a tail.
fn baseline(s: &Strokes, text: &[char], beside: &[Point]) -> Affine {
    let stands = |c: &char| c.is_ascii_alphanumeric() && !"gjpqyQ".contains(*c);
    let of = |i: usize| {
        let all = s.0.iter().flatten();
        foot(all.filter(|p| p.1 == i).map(|p| p.0))
    };
    let feet = text.iter().enumerate().filter(|(_, c)| stands(c));
    let mut feet: Vec<Point> = feet.filter_map(|(i, _)| of(i)).collect();
    // The network is ahead of the pen, so the tail of a y can count as the o
    // after it. In a short word that would be the foot of the word.
    let line = line_through(beside, 0.0);
    if let Some((slope, height)) = line {
        feet.retain(|p| p.y - (height + slope * p.x) < TAIL);
    }
    let (slope, height) = line_through(&feet, line.map_or(0.0, |l| l.0))
        .or(line)
        .unwrap_or_else(|| {
            let ink = around(s.0.iter().flatten().map(|p| p.0));
            (0.0, ink.map_or(0.0, |b| b.y1))
        });
    Affine::new([1.0, -slope, 0.0, 1.0, 0.0, -height])
}

/// The slope of the line through `feet` and its height at x = 0. Too few feet
/// say nothing about the slope: it is `usual` then.
fn line_through(feet: &[Point], usual: f64) -> Option<(f64, f64)> {
    // The middle of the slopes between all pairs: a letter whose tail went
    // to its neighbour does not tilt it.
    let mut slopes = Vec::new();
    if feet.len() >= 4 {
        for (i, a) in feet.iter().enumerate() {
            let others = feet[i + 1..].iter().filter(|b| (b.x - a.x).abs() > 0.1);
            slopes.extend(others.map(|b| (b.y - a.y) / (b.x - a.x)));
        }
    }
    let slope = if slopes.is_empty() {
        usual
    } else {
        Some(median(slopes))
            .filter(|s| s.abs() <= STEEPEST)
            .unwrap_or(0.0)
    };
    let heights: Vec<f64> = feet.iter().map(|p| p.y - slope * p.x).collect();
    (!heights.is_empty()).then(|| (slope, median(heights)))
}

/// How far the writing leans to the right per height: the middle of its
/// nearly upright pieces, longer ones counting more.
fn slant(s: &Strokes) -> f64 {
    let mut leans: Vec<(f64, f64)> =
        s.0.iter()
            .flat_map(|stroke| stroke.windows(2))
            .map(|two| two[1].0 - two[0].0)
            .filter(|v| v.y.abs() > 0.02 && v.x.abs() < 0.7 * v.y.abs())
            .map(|v| (-v.x / v.y, v.y.abs()))
            .collect();
    leans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = leans.iter().map(|l| l.1).sum::<f64>() / 2.0;
    let mut sum = 0.0;
    let middle = leans.iter().find(|l| {
        sum += l.1;
        sum >= half
    });
    middle.map_or(0.0, |l| l.0)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::marks::around;
    use crate::reader::PASS;
    use crate::testing::{real_model, senseless, tiny, tiny_with};

    fn go(line: &str, seed: u64) -> Result<WrittenLine, WriteError> {
        write_line(&tiny(), line, 0.5, seed, &Control::new())
    }

    /// The parts of a line with the real model.
    fn real(m: &Model, line: &str, seed: u64) -> Vec<(String, Written)> {
        let parts = parts(&clean(line));
        let written = write_parts(m, &parts, 1.3, seed, &Control::new(), 4).unwrap();
        let all = parts.into_iter().zip(written);
        all.filter_map(|(part, w)| match part {
            Part::Net { text, .. } => Some((text, w?)),
            _ => None,
        })
        .collect()
    }

    fn of(w: &Written, letter: usize) -> Option<Rect> {
        let all = w.strokes.0.iter().flatten();
        around(all.filter(|p| p.1 == letter).map(|p| p.0))
    }

    fn write_line(
        m: &Model,
        line: &str,
        neatness: f64,
        seed: u64,
        control: &Control,
    ) -> Result<WrittenLine, WriteError> {
        let options = Options::default().neatness(neatness).seed(seed);
        m.write(line, &options, control)
    }

    #[test]
    fn a_program_can_share_a_model_and_limit_its_threads() {
        fn shared<T: Send + Sync + 'static>(_: &T) {}
        let m = tiny();
        shared(&m);
        shared(&Control::new());
        let all = m.write("ab c", &Options::default().seed(3), &Control::new());
        for threads in [0, 1, 2] {
            let options = Options::default().seed(3).threads(threads);
            assert_eq!(m.write("ab c", &options, &Control::new()), all);
        }
    }

    #[test]
    fn a_senseless_model_still_gives_finite_strokes() {
        for seed in 0..4 {
            let line = write_line(&senseless(), "abc a", 0.5, seed, &Control::new()).unwrap();
            let mut numbers = line.strokes.iter().flatten().flatten();
            assert!(numbers.all(|v| v.is_finite()), "{seed}");
            assert!(line.hard_to_read);
        }
    }

    #[test]
    fn a_written_line_is_done() {
        for line in ["abc abc", "", " ", "%"] {
            let control = Control::new();
            write_line(&tiny(), line, 0.5, 1, &control).unwrap();
            assert_eq!(control.progress(), 1.0, "{line:?}");
        }
    }

    #[test]
    fn an_empty_line_is_fine() {
        for line in ["", "  \u{a0}"] {
            let w = go(line, 1).unwrap();
            assert!(w.strokes.is_empty() && !w.hard_to_read && w.unsure.is_empty());
        }
    }

    #[test]
    fn unknown_characters_are_refused_first() {
        assert_eq!(go("a😀", 1), Err(WriteError::Unsupported(vec!['😀'])));
        // The tiny model knows only a, b, c and the full stop.
        assert_eq!(go("aßxbx", 1), Err(WriteError::Unsupported(vec!['ß', 'x'])));
    }

    #[test]
    fn a_refused_character_can_be_seen_in_the_message() {
        let message = WriteError::Unsupported(vec!['Ж', '\u{202e}', '\u{7}']).to_string();
        assert_eq!(
            message,
            "these characters cannot be written: Ж U+202E U+0007"
        );
    }

    #[test]
    fn a_stray_dot_is_seen() {
        let dot = |x: f64, i| vec![(Point::new(x, 2.9), i), (Point::new(x + 0.05, 2.92), i)];
        let stray = |text: &str, at: f64, letter: usize| {
            let mut s = row(0.0);
            s.0.push(dot(at, letter));
            has_stray_dot(&s, &text.chars().collect::<Vec<_>>())
        };
        assert!(stray("101010", -0.3, 0));
        assert!(stray("roller", 2.8, 5));
        // On the ink of a letter nobody sees it.
        assert!(!stray("101010", 0.02, 0));
        // Letters and signs with a dot; the network may be one letter ahead.
        assert!(!stray("inland", -0.3, 0) && !stray("inland", -0.3, 1));
        assert!(!stray("gaven.", 2.8, 5) && !stray("Hello!", 2.8, 5));
        assert!(!has_stray_dot(&row(0.0), &['a'; 6]));
        assert!(!has_stray_dot(&Strokes::default(), &[]));
    }

    #[test]
    fn an_unclear_letter_is_put_on_the_line() {
        let extra = [(1, Extra::Mark(crate::letters::Mark::Acute))];
        let mut unclear = 0;
        for seed in 0..20 {
            let one = try_part(
                &tiny(),
                &['b', 'a', 'c'],
                &extra,
                1.0,
                &[seed],
                &AtomicBool::new(false),
            )
            .unwrap();
            for at in one[0].letters.iter().filter(|l| !l.clear) {
                unclear += 1;
                assert!(at.bounds.y1.abs() < 0.3 * x_height(&tiny()), "{seed}");
            }
        }
        assert!(unclear > 0);
    }

    /// Two letters i, the first with a dot, and the marks both get.
    fn marked_try(score: f32, clear: bool, shift: f64) -> Try {
        let line = |x: f64, from: f64, to: f64, i| {
            let point = |k: usize| (Point::new(x, from + (to - from) * k as f64 / 6.0), i);
            (0..=6).map(point).collect::<Vec<_>>()
        };
        let x = shift + 0.2;
        Try {
            strokes: Strokes(vec![
                line(shift, -0.5, 0.0, 0),
                line(shift, -0.8, -0.77, 0),
                line(x, -0.5, 0.0, 1),
            ]),
            letters: vec![Letter {
                bounds: Rect::new(x, -0.5, x, 0.0),
                clear,
            }],
            score,
            stray_dot: false,
        }
    }

    /// Writes `ii` with tries made by `one` from their number.
    fn best_of(one: impl Fn(usize) -> Try + Sync) -> Written {
        best_with(&tiny(), one)
    }

    /// The same with the model `m`.
    fn best_with(m: &Model, one: impl Fn(usize) -> Try + Sync) -> Written {
        let extra = [(1, Extra::Mark(crate::letters::Mark::Acute))];
        let number = |seed: &u64| (0..TRIES).find(|i| Rng::derive(5, *i as u64) == *seed);
        let make =
            |_: usize, seeds: &[u64]| Some(seeds.iter().map(|s| one(number(s).unwrap())).collect());
        let work = [Work {
            seed: 5,
            round: ROUND,
        }];
        let passes = |t: &Try| t.passes(m.pass());
        let mut tries = in_rounds(&work, 2, &Control::new(), &passes, &make).unwrap();
        take_best(m, &['i', 'i'], &extra, 5, tries.remove(0)).unwrap()
    }

    #[test]
    fn the_best_try_is_taken() {
        let place = |w: &Written| w.strokes.0[0][0].0.x;
        // The second round has two that pass; the better one is taken.
        let w = best_of(|i| match i {
            5 => marked_try(PASS / 2.0, true, 5.0),
            6 => marked_try(PASS / 4.0, true, 6.0),
            _ => marked_try(PASS * 2.0, true, i as f64),
        });
        assert_eq!((place(&w), w.counts.tries), (6.0, 2 * ROUND));
        assert!(!w.hard_to_read && w.unsure.is_empty());
        // None passes: hard to read is better than a mark in a wrong place.
        let w = best_of(|i| marked_try(if i == 9 { 0.5 } else { 0.0 }, i == 9, i as f64));
        assert_eq!((place(&w), w.counts.tries), (9.0, TRIES));
        assert!(w.hard_to_read && w.unsure.is_empty());
        // Nothing else there: the mark is named.
        let w = best_of(|i| marked_try(0.0, false, i as f64));
        assert_eq!((place(&w), w.unsure), (0.0, vec!['í']));
    }

    #[test]
    fn the_limit_decides_hard_to_read() {
        let score = |_| marked_try(0.3, true, 0.0);
        let w = best_with(&tiny().with_pass(0.4), score);
        assert!(!w.hard_to_read);
        assert_eq!((w.counts.tries, w.counts.passed), (ROUND, ROUND));
        let w = best_with(&tiny(), score);
        assert!(w.hard_to_read);
        assert_eq!((w.counts.tries, w.counts.passed), (TRIES, 0));
    }

    /// The tiny model writes nothing that can be read with the usual limit.
    #[test]
    fn a_part_passes_with_the_limit_of_its_model() {
        let written = |m: &Model, seed| {
            let parts = parts("abc");
            let mut all = write_parts(m, &parts, 1.3, seed, &Control::new(), 2).unwrap();
            all.remove(0).unwrap()
        };
        let own = tiny_with(" abc.", 1000.0);
        for seed in 0..4 {
            let w = written(&tiny(), seed);
            assert!(w.hard_to_read);
            assert_eq!((w.counts.tries, w.counts.passed), (TRIES, 0));
            let w = written(&own, seed);
            assert!(!w.hard_to_read, "{seed}");
            assert_eq!(w.counts.tries, ROUND, "{seed}");
            assert!(w.counts.passed > 0, "{seed}");
        }
    }

    #[test]
    fn a_letter_is_clear_with_the_limit_of_its_model() {
        let extra = [(0, Extra::Mark(crate::letters::Mark::Acute))];
        let tries = |pass| {
            // The letters of the words that begin with a Z.
            let m = tiny_with(" zeo.", pass);
            let seeds: Vec<u64> = (0..8).collect();
            try_letter(&m, 'Z', &extra, 1.3, &seeds, &AtomicBool::new(false)).unwrap()
        };
        let clear = |t: &Try| t.letters[0].clear;
        let (usual, own) = (tries(PASS), tries(1000.0));
        let between = |t: &&Try| (PASS..1000.0).contains(&t.score);
        assert!(usual.iter().filter(between).count() > 0);
        for (usual, own) in usual.iter().zip(&own) {
            assert_eq!(usual.score, own.score);
            assert!(!clear(usual) && !usual.passes(PASS));
            assert_eq!(clear(own), own.score < 1000.0);
        }
    }

    #[test]
    fn a_mark_takes_no_dot_of_a_neighbour() {
        let w = best_of(|_| marked_try(0.0, true, 0.0));
        // Both stems, the dot of the first and the accent of the second.
        let letters: Vec<usize> = w.strokes.0.iter().map(|s| s[0].1).collect();
        assert_eq!(letters, [0, 0, 1, 1]);
    }

    #[test]
    fn a_separate_mark_is_the_same_letter() {
        assert_eq!(go("a\u{308}b", 3).unwrap(), go("äb", 3).unwrap());
    }

    #[test]
    fn the_length_is_the_one_that_counts() {
        assert_eq!(line_length("  a\u{308}  b\u{ad} "), 3);
        let longest = format!("{}a\u{308}", "*".repeat(MAX_LINE_CHARS - 1));
        assert_eq!(line_length(&longest), MAX_LINE_CHARS);
        assert!(go(&longest, 1).is_ok());
    }

    #[test]
    fn a_long_line_is_refused() {
        assert_eq!(go(&"a".repeat(201), 1), Err(WriteError::TooLong(201)));
        assert!(go(&"*".repeat(200), 1).is_ok());
    }

    #[test]
    fn signs_only_needs_no_network() {
        let w = go("***", 1).unwrap();
        assert!(!w.hard_to_read);
        assert_eq!(w.strokes.len(), 9);
        let middle = |s: &[Vec<[f64; 2]>]| {
            let xs = s.iter().flatten().map(|p| p[0]);
            xs.sum::<f64>() / s.iter().flatten().count() as f64
        };
        let at: Vec<f64> = w.strokes.chunks(3).map(middle).collect();
        assert!(at[0] + 0.3 < at[1] && at[1] + 0.3 < at[2], "{at:?}");
    }

    #[test]
    fn cancel_gives_cancelled() {
        let m = tiny();
        let line = "abc ".repeat(49);
        let set = Control::new();
        set.cancel();
        assert_eq!(
            write_line(&m, &line, 0.5, 1, &set),
            Err(WriteError::Cancelled)
        );
        let control = Control::new();
        std::thread::scope(|s| {
            let writing = s.spawn(|| {
                let mut seed = 0;
                loop {
                    seed += 1;
                    if let Err(e) = write_line(&m, &line, 0.5, seed, &control) {
                        return e;
                    }
                }
            });
            std::thread::sleep(Duration::from_millis(20));
            // Without the cancel it would write forever.
            control.cancel();
            assert_eq!(writing.join().unwrap(), WriteError::Cancelled);
        });
    }

    #[test]
    fn threads_do_not_change_the_result() {
        let m = tiny();
        for line in ["ab ä*c", "abc cab", "AB a"] {
            let go = |threads| write_with(&m, line, 0.5, 7, &Control::new(), threads);
            for threads in [2, 3, 8, 16] {
                assert_eq!(go(1), go(threads), "{line}, {threads} threads");
            }
        }
    }

    #[test]
    fn strokes_are_clean() {
        for seed in 0..5 {
            let w = go("abc ä. $ [á] cab", seed).unwrap();
            let all: Vec<_> = w.strokes.iter().flatten().collect();
            assert!(all.iter().all(|p| p[0].is_finite() && p[1].is_finite()));
            assert!(w.strokes.iter().all(|s| s.len() >= 2));
            let left = all.iter().map(|p| p[0]).fold(f64::MAX, f64::min);
            assert!(left.abs() < 1e-9, "{left}");
        }
    }

    #[test]
    fn neatness_is_kept_in_range() {
        let m = tiny();
        let go = |n| write_line(&m, "abc", n, 1, &Control::new()).unwrap();
        assert_eq!(go(7.0), go(1.0));
        assert_eq!(go(-1.0), go(0.0));
        assert_eq!(go(f64::NAN), go(0.5));
        assert_ne!(go(0.0), go(1.0));
    }

    /// Letters as upright lines, 0.5 apart and 0.8 high, their feet on a
    /// slope.
    fn row(slope: f64) -> Strokes {
        let one = |i: usize| {
            let x = i as f64 * 0.5;
            let foot = 3.0 + slope * x;
            vec![(Point::new(x, foot - 0.8), i), (Point::new(x, foot), i)]
        };
        Strokes((0..6).map(one).collect())
    }

    #[test]
    fn a_slope_is_taken_out() {
        let text: Vec<char> = "abcdef".chars().collect();
        let to = baseline(&row(0.1), &text, &[]);
        for stroke in row(0.1).0 {
            assert!((to * stroke[1].0).y.abs() < 1e-9);
        }
        // Too steep to be the writing: only moved.
        let to = baseline(&row(0.3), &text, &[]);
        assert_eq!(to.as_coeffs()[1], 0.0);
        // A descender does not pull it down.
        let mut s = row(0.0);
        s.0[2][1].0.y += 0.5;
        let to = baseline(&s, &"abgdef".chars().collect::<Vec<_>>(), &[]);
        assert!((to * s.0[0][1].0).y.abs() < 1e-9 && to.as_coeffs()[1].abs() < 1e-9);
        // Few letters, or none that count.
        assert!(baseline(&row(0.1), &['g', 'g'], &[]).is_finite());
        assert!(baseline(&Strokes::default(), &[], &[]).is_finite());
    }

    #[test]
    fn a_tail_does_not_raise_a_short_word() {
        // `beside` stands on 3.0 as the row does; it says where the line is.
        let beside: Vec<Point> = [-4.0, -3.0, -2.0, -1.0, 4.0, 5.0, 6.0]
            .map(|x| Point::new(x, 3.0))
            .to_vec();
        // The network was at the o while it still made the tail of the y.
        let mut s = row(0.0);
        s.0.truncate(3);
        s.0[0][1].0.y += 0.6;
        s.0[1].insert(0, (Point::new(0.1, 3.6), 1));
        let u = |to: Affine| (to * s.0[2][1].0).y;
        let to = baseline(&s, &['y', 'o', 'u'], &beside);
        assert!(u(to).abs() < 1e-9, "{}", u(to));
        // The slope of three letters is that of the letters around them.
        let sloping: Vec<Point> = beside
            .iter()
            .map(|p| Point::new(p.x, 3.0 + 0.1 * p.x))
            .collect();
        let to = baseline(&row(0.1), &['a', 'b', 'c'], &sloping);
        assert!((to * row(0.1).0[5][1].0).y.abs() < 1e-9);
        // No letter that stands: the line of the others counts.
        s.0.truncate(1);
        let to = baseline(&s, &['y'], &beside);
        assert!((to * Point::new(0.0, 3.0)).y.abs() < 1e-9);
        // A word a little lower than its neighbours still stands on its own feet.
        let mut s = row(0.0);
        s.map(Affine::translate((0.0, 0.1)));
        let to = baseline(&s, &"abcdef".chars().collect::<Vec<_>>(), &beside);
        assert!((to * s.0[0][1].0).y.abs() < 1e-9);
    }

    #[test]
    fn a_stand_in_needs_whole_neighbours() {
        // s, o and e as zigzags; the o is replaced by an oe.
        let zigzag = |i: usize, n: usize| {
            let point = |k: usize| {
                let y = if k.is_multiple_of(2) { 0.0 } else { -0.5 };
                (Point::new(i as f64 * 0.6 + k as f64 * 0.04, y), i)
            };
            (0..n).map(point).collect::<Vec<_>>()
        };
        let text = ['s', 'o', 'e'];
        let whole = Strokes((0..3).map(|i| zigzag(i, 10)).collect());
        assert!(neighbours_clear(&whole, &text, 1, 0.5));
        // Nearly all of the s was taken for the o and would go with it.
        let mut cut = whole.clone();
        cut.0[0].truncate(3);
        assert!(!neighbours_clear(&cut, &text, 1, 0.5));
        // A full stop is always small.
        assert!(neighbours_clear(&cut, &['.', 'o', 'e'], 1, 0.5));
        assert!(neighbours_clear(&whole, &text, 0, 0.5));
    }

    #[test]
    fn the_slant_is_measured() {
        let lean = |by: f64| {
            let mut s = row(0.0);
            for stroke in &mut s.0 {
                stroke[0].0.x += 0.8 * by;
            }
            slant(&s)
        };
        assert!((lean(0.3) - 0.3).abs() < 1e-9);
        assert!((lean(-0.1) + 0.1).abs() < 1e-9);
        assert_eq!(slant(&Strokes::default()), 0.0);
    }

    #[test]
    #[ignore = "needs the real model"]
    fn a_long_word_is_whole() {
        let (m, _) = real_model();
        let word = "Donaudampfschifffahrtsgesellschaftskapitänsmützenabzeichen";
        for (text, w) in real(&m, word, 1) {
            for i in 0..text.chars().count() {
                assert!(of(&w, i).is_some(), "{i} of {text}");
            }
        }
        let w = write_line(&m, word, 0.5, 1, &Control::new()).unwrap();
        assert!(!w.hard_to_read && w.unsure.is_empty(), "{:?}", w.unsure);
    }

    #[test]
    #[ignore = "needs the real model"]
    fn capitals_are_one_high() {
        let (m, _) = real_model();
        let mut heights: Vec<f64> = (0..4)
            .flat_map(|seed| real(&m, "Hello Tim, the Lion", seed))
            .flat_map(|(text, w)| {
                let capitals = text
                    .chars()
                    .enumerate()
                    .filter(|c| c.1.is_ascii_uppercase());
                capitals
                    .filter_map(|(i, _)| Some(of(&w, i)?.height()))
                    .collect::<Vec<_>>()
            })
            .collect();
        heights.sort_by(f64::total_cmp);
        let middle = heights[heights.len() / 2];
        assert!((0.8..=1.2).contains(&middle), "{heights:?}");
    }

    #[test]
    #[ignore = "needs the real model"]
    fn a_line_stays_level() {
        let (m, _) = real_model();
        let line = "The summer in our town is warm and sunny";
        for (text, w) in real(&m, line, 3) {
            let feet: Vec<f64> = text
                .chars()
                .enumerate()
                .filter(|(_, c)| c.is_ascii_alphabetic() && !"gjpqy".contains(*c))
                .filter_map(|(i, _)| Some(of(&w, i)?.y1))
                .collect();
            let third = feet.len() / 3;
            let middle = |v: &[f64]| median(v.to_vec());
            let (a, b) = (middle(&feet[..third]), middle(&feet[2 * third..]));
            assert!((a - b).abs() < 0.15 && a.abs() < 0.15, "{a} {b}");
        }
    }

    #[test]
    #[ignore = "needs the real model"]
    fn a_short_word_stands_on_the_line() {
        let (m, _) = real_model();
        // The top of a small letter says where the word is, whatever its feet.
        for (word, small) in [("you!", 2), ("yes", 2), ("eggs", 3), ("gut", 1)] {
            for seed in 0..6 {
                for (_, w) in real(&m, word, seed) {
                    let top = of(&w, small).unwrap().y0;
                    let off = top + x_height(&m);
                    assert!(off.abs() < 0.3, "{word} {seed}: {off}");
                }
            }
        }
    }
}
