//! What a person said about the lines that were read.

use std::fmt;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// What the person said about a line that was read: the right text, or not to learn from it.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Answer {
    /// The right text of the line.
    Text(String),
    /// Do not learn from the line. As JSON `{"leaveOut": true}`.
    #[serde(serialize_with = "write_true", deserialize_with = "read_true")]
    LeaveOut,
}

fn write_true<S: Serializer>(s: S) -> Result<S::Ok, S::Error> {
    s.serialize_bool(true)
}

fn read_true<'de, D: Deserializer<'de>>(d: D) -> Result<(), D::Error> {
    if bool::deserialize(d)? {
        Ok(())
    } else {
        Err(D::Error::custom("leaveOut is always true"))
    }
}

impl fmt::Debug for Answer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Answer::Text(text) => write!(f, "Text({} characters)", text.chars().count()),
            Answer::LeaveOut => f.write_str("LeaveOut"),
        }
    }
}
