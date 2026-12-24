//! Writing the sample sheet, for the example
//! `sheet`.

use std::time::Instant;

use crate::control::Control;
use crate::line::{Counts, write_with};
use crate::net::Rng;
use crate::{Model, WrittenLine};

/// The sample sheet and its totals.
pub struct Sheet {
    pub svg: String,
    pub summary: String,
}

/// Writes every line of `sentences` ("Language: text") once, or only those
/// of the `languages`.
pub fn sheet(m: &Model, sentences: &str, seed: u64, languages: &[&str]) -> Sheet {
    type Row<'a> = (&'a str, &'a str, WrittenLine, Counts, f64);
    let lines: Vec<(&str, &str)> = sentences
        .lines()
        .filter_map(|line| line.split_once(": "))
        .filter(|(language, _)| languages.is_empty() || languages.contains(language))
        .collect();
    // One line after another on all cores, as in the app.
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut rows: Vec<(usize, Row)> = Vec::new();
    for (i, (language, text)) in lines.iter().enumerate() {
        let start = Instant::now();
        let seed = Rng::derive(seed, i as u64);
        let line = write_with(m, text, 0.5, seed, &Control::new(), threads);
        let (line, counts) = line.expect("the sentences can be written");
        let seconds = start.elapsed().as_secs_f64();
        rows.push((i, (language, text, line, counts, seconds)));
    }

    let (mut svg, mut summary) = (String::new(), String::new());
    let mut total = (0, 0, 0, 0, 0.0);
    let mut by_language: Vec<(&str, Counts)> = Vec::new();
    for (i, (language, text, line, counts, seconds)) in &rows {
        let (x, y) = ((i % 2) as f64 * 34.0 + 1.0, (i / 2) as f64 * 3.4 + 2.4);
        let mut note = String::new();
        if line.hard_to_read {
            note.push_str(" hard to read");
        }
        if !line.unsure.is_empty() {
            note.push_str(" unsure: ");
            note.extend(&line.unsure);
        }
        let text = text.replace('&', "&amp;").replace('<', "&lt;");
        svg += &format!(
            "<text x='{x}' y='{}' fill='#888'>{language}: {text} \
             ({seconds:.1} s, {}/{})<tspan fill='red'>{note}</tspan></text>\
             <path stroke='#cde' d='M{x} {y}h32'/>",
            y - 1.6,
            counts.passed,
            counts.tries,
        );
        for stroke in &line.strokes {
            svg += "<path d='M";
            for [px, py] in stroke {
                svg += &format!("{:.3} {:.3} ", px + x, py + y);
            }
            svg += "'/>";
        }
        total.0 += counts.tries;
        total.1 += counts.passed;
        total.2 += usize::from(line.hard_to_read);
        total.3 += line.unsure.len();
        total.4 += seconds;
        match by_language.last_mut() {
            Some((l, c)) if l == language => {
                c.tries += counts.tries;
                c.passed += counts.passed;
            }
            _ => by_language.push((language, *counts)),
        }
    }
    for (language, c) in by_language {
        let share = 100 * c.passed / c.tries.max(1);
        summary += &format!("{language}: {share} % of {} tries\n", c.tries);
    }
    summary += &format!(
        "{} lines, {} of {} tries passed, {} hard to read, {} unsure marks, {:.1} s per line",
        rows.len(),
        total.1,
        total.0,
        total.2,
        total.3,
        total.4 / rows.len().max(1) as f64
    );
    let height = rows.len().div_ceil(2) as f64 * 3.4 + 1.5;
    Sheet {
        svg: format!(
            "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 68 {height}'>\
             <rect width='68' height='{height}' fill='white'/><g fill='none' stroke='#113' \
             stroke-width='.07' stroke-linecap='round' stroke-linejoin='round'>\
             <g font-family='sans-serif' font-size='.55'>{}</g></g></svg>",
            svg.replace("<text ", "<text stroke='none' ")
        ),
        summary,
    }
}
