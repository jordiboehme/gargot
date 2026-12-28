//! The written lines and what they are good for.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize, Serializer};
use sha2::{Digest, Sha256};

use crate::{Answer, Stroke};

/// A written line. [`Line::new`] makes one.
#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct Line {
    /// The [`line_id`] of its strokes.
    pub id: String,
    /// What the line says, as it was read.
    pub text: String,
    /// The title of its note. Empty without notes.
    pub note: String,
    /// The page number in the note, from 1. 0 without notes.
    pub page: usize,
    /// In pen order, as x and y in any unit, y down. All lines of one call must have the same
    /// unit. The writing should have about the same size, too. A few large headings do no harm.
    /// When many lines are three times larger than the others, scale them down first, or small
    /// lines can be left out.
    ///
    /// They are written to 1 decimal: enough to show the ink in page pixels, too rough for a
    /// unit like inches. So the id of a line that was read back does not come from them.
    #[serde(serialize_with = "write_rounded")]
    pub strokes: Vec<Stroke>,
}

impl Line {
    /// A line with its text and its pen strokes, without a note: set `note` and `page` when it
    /// has one. The id is the [`line_id`] of the strokes.
    pub fn new(text: impl Into<String>, strokes: Vec<Stroke>) -> Line {
        Line {
            id: line_id(&strokes),
            text: text.into(),
            note: String::new(),
            page: 0,
            strokes,
        }
    }
}

fn write_rounded<S: Serializer>(strokes: &[Stroke], s: S) -> Result<S::Ok, S::Error> {
    let mut strokes = strokes.to_vec();
    for v in strokes.iter_mut().flatten().flatten() {
        *v = (*v * 10.0).round() / 10.0;
    }
    strokes.serialize(s)
}

/// Without text, strokes and title: they must not reach a log.
impl fmt::Debug for Line {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Line")
            .field("id", &self.id)
            .field("page", &self.page)
            .finish_non_exhaustive()
    }
}

/// The id of a line: the same strokes always have the same. In another unit they have another,
/// so keep the unit, or the answers do not find their lines.
pub fn line_id(strokes: &[Stroke]) -> String {
    let mut hash = Sha256::new();
    for stroke in strokes {
        hash.update((stroke.len() as u64).to_le_bytes());
        for v in stroke.iter().flatten() {
            hash.update((*v as f32).to_le_bytes());
        }
    }
    hex(&hash.finalize()[..8])
}

/// `bytes` in lowercase hex.
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// What the lines are good for. `good`, `ask` and `left_out` together are all lines.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct Look {
    /// The lines to learn from.
    pub good: usize,
    /// The lines whose text may be wrong. A stored look has all of them, also those that
    /// got an answer since: see [`Look::apply`].
    pub ask: Vec<Line>,
    /// The lines whose text is wrong, that cannot be learned from or that the person left out.
    pub left_out: usize,
    /// The lines that were read as a practice sentence.
    pub practice: usize,
    /// The characters that the lines have too little of.
    pub rare: String,
}

impl Look {
    /// Counts the lines that have an answer now, without judging them again.
    pub fn apply(&mut self, answers: &BTreeMap<String, Answer>) {
        self.ask.retain(|line| {
            match answers.get(&line.id) {
                Some(Answer::Text(_)) => self.good += 1,
                Some(Answer::LeaveOut) => self.left_out += 1,
                None => return true,
            }
            false
        });
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn strokes() -> Vec<Stroke> {
        vec![vec![[1.0, 2.0], [3.5, 4.0]], vec![[5.0, 6.0]]]
    }

    #[test]
    fn the_id_of_a_line_is_that_of_its_points() {
        let id = line_id(&strokes());
        // SHA-256 of 2, 1.0, 2.0, 3.5, 4.0, 1, 5.0, 6.0 (lengths as u64, points as f32).
        assert_eq!(id, "de04b0fbae3fcd00");
        assert_eq!(id, line_id(&strokes()));
        let mut moved = strokes();
        moved[0][1][0] += 0.5;
        assert_ne!(id, line_id(&moved));
        // The same points in other strokes.
        let split = vec![vec![[1.0, 2.0]], vec![[3.5, 4.0], [5.0, 6.0]]];
        assert_ne!(id, line_id(&split));
    }

    #[test]
    fn a_new_line_has_the_id_of_its_strokes_and_no_note() {
        let line = Line::new("one", strokes());
        assert_eq!(line.id, line_id(&strokes()));
        assert_eq!((&line.text[..], line.strokes), ("one", strokes()));
        assert_eq!((&line.note[..], line.page), ("", 0));
    }

    #[test]
    fn debug_of_a_line_has_no_content() {
        let line = Line {
            id: "0011223344556677".into(),
            text: "secret words".into(),
            strokes: vec![vec![[1234.5, 6789.5]]],
            note: "private title".into(),
            page: 3,
        };
        let shown = format!("{line:?}");
        for content in ["secret", "private", "1234", "6789"] {
            assert!(!shown.contains(content), "{shown}");
        }
        assert!(shown.contains("0011223344556677"));
    }

    #[test]
    fn a_look_is_printed_as_the_app_reads_it() {
        let line = Line {
            id: "a".into(),
            text: "one".into(),
            strokes: vec![vec![[12.34, 0.05], [7.0, -1.26]]],
            note: "Diary".into(),
            page: 2,
        };
        let look = Look {
            good: 1,
            ask: vec![line],
            left_out: 2,
            practice: 6,
            rare: "JQ".into(),
        };
        assert_eq!(
            serde_json::to_value(look).unwrap(),
            json!({
                "good": 1, "leftOut": 2, "practice": 6, "rare": "JQ",
                "ask": [{
                    "id": "a", "text": "one", "note": "Diary", "page": 2,
                    "strokes": [[[12.3, 0.1], [7.0, -1.3]]],
                }],
            })
        );
    }

    #[test]
    fn later_answers_are_counted() {
        let line = |id: &str| Line {
            id: id.into(),
            ..Line::new("one", strokes())
        };
        let mut look = Look {
            good: 0,
            ask: vec![line("a"), line("b"), line("c")],
            left_out: 0,
            practice: 0,
            rare: String::new(),
        };
        look.apply(&BTreeMap::from([
            ("a".to_string(), Answer::Text("two".into())),
            ("b".to_string(), Answer::LeaveOut),
        ]));
        assert_eq!((look.good, look.left_out, look.ask.len()), (1, 1, 1));
        assert_eq!(look.ask[0].id, "c");
    }
}
