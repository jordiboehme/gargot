//! Letters for words in capitals. The network learned from sentences: it can
//! write one capital at the start of a word, but no two in a row. So each
//! letter is written at the start of a short word and only that letter kept.

use std::sync::atomic::AtomicBool;

use kurbo::{Affine, Rect, Vec2};

use crate::marks::around;
use crate::model::Model;
use crate::net::Rng;
use crate::phrase::{Strokes, write_first_many};

/// How high a letter comes out, in cap heights. Outside it lost a stroke or
/// got one too many.
const CAPITAL: std::ops::RangeInclusive<f64> = 0.7..=1.5;
const SMALL: std::ops::RangeInclusive<f64> = 0.3..=1.1;
/// How much the heights differ in one word.
const VARY: f64 = 0.05;

/// The words that begin with `letter`, for one try each. For three letters a
/// small one is made larger: it has the same shape and comes out better.
fn words(letter: char) -> &'static [&'static str] {
    match letter {
        'A' => &["An", "Ar", "Am"],
        'B' => &["Be", "Bu"],
        'C' => &["Co", "Ca"],
        'D' => &["De", "Da"],
        'E' => &["E", "Em", "Ea", "Et"],
        'F' => &["Fe", "Fo"],
        'G' => &["Ge"],
        'H' => &["He"],
        'I' => &["It", "If", "I"],
        'J' => &["Ja"],
        'K' => &["Ki", "Ka"],
        'L' => &["Le"],
        'M' => &["Ma"],
        'N' => &["Ne"],
        'O' => &["of", "on", "or"],
        'P' => &["Pe"],
        'Q' => &["Qu"],
        'R' => &["Re"],
        'S' => &["So"],
        'T' => &["Te"],
        'U' => &["Us", "Un", "Ur"],
        'V' => &["Ve"],
        'W' => &["We"],
        'X' => &["xe", "xi"],
        'Y' => &["Ye"],
        _ => &["ze", "zo"],
    }
}

/// `letter` written once for each of the `seeds`, side by side: one cap
/// height high on y = 0, and its score. `None` when `cancel` was set meanwhile.
pub(crate) fn write_capitals(
    m: &Model,
    letter: char,
    cap_height: f64,
    bias: f32,
    seeds: &[u64],
    cancel: &AtomicBool,
) -> Option<Vec<(Strokes, f32)>> {
    let choice = words(letter);
    let mut rngs: Vec<Rng> = seeds.iter().map(|s| Rng::new(Rng::derive(*s, 1))).collect();
    let words: Vec<&str> = rngs
        .iter_mut()
        .map(|rng| choice[(rng.uniform() * choice.len() as f64) as usize % choice.len()])
        .collect();
    let pieces = write_first_many(m, &words, bias, seeds, cancel)?;
    let all = pieces.into_iter().zip(words).zip(&mut rngs);
    let all = all.map(|((mut piece, word), rng)| {
        let points = piece.strokes.0.iter().flatten().map(|p| p.0);
        let bounds = around(points).unwrap_or(Rect::ZERO);
        let height = bounds.height() / cap_height;
        let small = word.starts_with(|c: char| c.is_ascii_lowercase());
        let usual = if small { SMALL } else { CAPITAL };
        if !usual.contains(&height) {
            piece.score += 1.0;
        }
        if height > 0.0 {
            let size = (1.0 + rng.around(VARY)) / bounds.height();
            let foot = Vec2::new(bounds.x0, bounds.y1);
            piece
                .strokes
                .map(Affine::scale(size) * Affine::translate(-foot));
        }
        if !is_whole(letter, &piece.strokes) {
            piece.score += 1.0;
        }
        (piece.strokes, piece.score)
    });
    Some(all.collect())
}

/// Whether `letter`, one high on y = 0, has all it needs to be told from
/// another. The reading network takes an E without its foot for an E.
fn is_whole(letter: char, strokes: &Strokes) -> bool {
    if letter != 'E' {
        return true;
    }
    let low = strokes.0.iter().flatten().filter(|p| p.0.y > -0.25);
    around(low.map(|p| p.0)).is_some_and(|b| b.width() >= 0.2)
}

#[cfg(test)]
mod tests {
    use kurbo::Point;

    use super::*;
    use crate::testing::real_model;

    #[test]
    fn every_capital_has_words_that_begin_with_it() {
        for letter in 'A'..='Z' {
            for word in words(letter) {
                let first = word.chars().next().unwrap();
                assert_eq!(first.to_ascii_uppercase(), letter, "{word}");
            }
        }
    }

    #[test]
    fn an_e_needs_its_foot() {
        let line = |points: &[(f64, f64)]| points.iter().map(|p| (Point::from(*p), 0)).collect();
        let bars = [
            line(&[(0.0, -1.0), (0.5, -1.0)]),
            line(&[(0.0, -0.5), (0.4, -0.5)]),
        ];
        let stem: Vec<(Point, usize)> = line(&[(0.0, -1.0), (0.0, 0.0)]);
        let foot = line(&[(0.0, 0.0), (0.4, -0.05)]);
        let f = Strokes([&[stem][..], &bars].concat());
        let e = Strokes([&f.0[..], &[foot]].concat());
        assert!(is_whole('E', &e) && !is_whole('E', &f) && is_whole('F', &f));
    }

    #[test]
    #[ignore = "needs the real model"]
    fn every_capital_comes_out_well() {
        let (m, _) = real_model();
        let cap = m.header().cap_height;
        // As many as `Model::write` makes.
        let tries = 16;
        let mut weak = Vec::new();
        for letter in 'A'..='Z' {
            let seeds: Vec<u64> = (0..tries).collect();
            let all =
                write_capitals(&m, letter, cap, 1.3, &seeds, &AtomicBool::new(false)).unwrap();
            let good = all.iter().filter(|t| t.1 < crate::reader::PASS).count();
            println!("{letter} {good} of {tries}");
            if good == 0 {
                weak.push(letter);
            }
        }
        assert!(weak.is_empty(), "{weak:?}");
    }

    #[test]
    #[ignore = "needs the real model"]
    fn a_capital_has_no_ink_of_the_word_before() {
        let (m, _) = real_model();
        // These tries kept the end of the e of "the" that is before them.
        for (letter, seed) in [('M', 288), ('T', 462)] {
            let cap = m.header().cap_height;
            let all =
                write_capitals(&m, letter, cap, 1.3, &[seed], &AtomicBool::new(false)).unwrap();
            let strokes = &all[0].0;
            let width = around(strokes.0.iter().flatten().map(|p| p.0))
                .unwrap()
                .width();
            assert!(width < 1.4, "{letter}: {width}");
        }
    }
}
