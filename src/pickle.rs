//! Reads the values in a Python pickle, and never runs anything.

use std::collections::HashMap;

/// The number of a [`Node`].
pub(crate) type Id = usize;

/// A value of the pickle. Values name each other by number, so a file can
/// neither build a tower that is too deep nor copy a value many times.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Node {
    Int(i64),
    Float(f64),
    Text(String),
    /// A list or a tuple.
    List(Vec<Id>),
    Dict(Vec<(Id, Id)>),
    /// A Python function or class, by its module and name.
    Global(String),
    /// What Python would call here, and with what. It is only noted.
    Call(Id, Id),
    /// Something that lies outside the pickle.
    Outside(Id),
    /// A value nobody needs.
    Other,
}

#[derive(Debug)]
pub(crate) struct Pickle {
    nodes: Vec<Node>,
    root: Id,
}

impl Pickle {
    /// The value in `bytes`, or `None` when it is broken or holds something
    /// Ductus never writes.
    pub(crate) fn read(bytes: &[u8]) -> Option<Pickle> {
        let mut m = Machine {
            rest: bytes,
            nodes: Vec::new(),
            stack: Vec::new(),
            marks: Vec::new(),
            memo: HashMap::new(),
        };
        while m.step()? {}
        let root = m.stack.pop()?;
        Some(Pickle {
            nodes: m.nodes,
            root,
        })
    }

    pub(crate) fn root(&self) -> Id {
        self.root
    }

    pub(crate) fn node(&self, id: Id) -> &Node {
        &self.nodes[id]
    }

    /// The value a dictionary has for `key`; the last one counts.
    pub(crate) fn get(&self, dict: Id, key: &str) -> Option<Id> {
        let Node::Dict(pairs) = self.node(dict) else {
            return None;
        };
        let is_key = |id: Id| matches!(self.node(id), Node::Text(t) if t == key);
        pairs.iter().rev().find(|(k, _)| is_key(*k)).map(|p| p.1)
    }
}

/// The stack machine a pickle is written for. Every step reads at least one
/// byte and makes at most one value, so a file sets its own limit.
struct Machine<'a> {
    rest: &'a [u8],
    nodes: Vec<Node>,
    stack: Vec<Id>,
    /// How high the stack was at each open mark.
    marks: Vec<usize>,
    memo: HashMap<u64, Id>,
}

impl<'a> Machine<'a> {
    fn take(&mut self, n: u64) -> Option<&'a [u8]> {
        let (taken, rest) = self.rest.split_at_checked(usize::try_from(n).ok()?)?;
        self.rest = rest;
        Some(taken)
    }

    /// A little endian number of `n` bytes, at most 8.
    fn number(&mut self, n: u64) -> Option<u64> {
        let bytes = self.take(n)?;
        Some(bytes.iter().rev().fold(0, |v, b| v << 8 | u64::from(*b)))
    }

    /// The text up to the end of the line.
    fn line(&mut self) -> Option<&'a str> {
        let end = self.rest.iter().position(|b| *b == b'\n')?;
        let line = self.take(end as u64)?;
        self.take(1)?;
        std::str::from_utf8(line).ok()
    }

    fn push(&mut self, node: Node) {
        self.stack.push(self.nodes.len());
        self.nodes.push(node);
    }

    /// Text with its length before it, in `n` bytes.
    fn text(&mut self, n: u64) -> Option<()> {
        let length = self.number(n)?;
        let text = String::from_utf8_lossy(self.take(length)?).into_owned();
        self.push(Node::Text(text));
        Some(())
    }

    fn skip(&mut self, n: u64) -> Option<()> {
        let length = self.number(n)?;
        self.take(length)?;
        self.push(Node::Other);
        Some(())
    }

    /// The last `n` values.
    fn last(&mut self, n: usize) -> Option<Vec<Id>> {
        let from = self.stack.len().checked_sub(n)?;
        Some(self.stack.split_off(from))
    }

    /// The values since the last mark.
    fn marked(&mut self) -> Option<Vec<Id>> {
        let from = self.marks.pop()?;
        (from <= self.stack.len()).then(|| self.stack.split_off(from))
    }

    /// Adds to the list on top of the stack.
    fn append(&mut self, more: Vec<Id>) -> Option<()> {
        if let Node::List(list) = &mut self.nodes[*self.stack.last()?] {
            list.extend(more);
        }
        Some(())
    }

    /// Adds keys and values to the dictionary on top of the stack.
    fn set(&mut self, more: &[Id]) -> Option<()> {
        if let Node::Dict(dict) = &mut self.nodes[*self.stack.last()?] {
            dict.extend(pairs(more));
        }
        Some(())
    }

    fn remember(&mut self, at: u64) -> Option<()> {
        self.memo.insert(at, *self.stack.last()?);
        Some(())
    }

    fn recall(&mut self, at: u64) -> Option<()> {
        self.stack.push(*self.memo.get(&at)?);
        Some(())
    }

    fn call(&mut self) -> Option<()> {
        let with = self.stack.pop()?;
        let what = self.stack.pop()?;
        let is_dict =
            matches!(&self.nodes[what], Node::Global(g) if g == "collections OrderedDict");
        self.push(if is_dict {
            Node::Dict(Vec::new())
        } else {
            Node::Call(what, with)
        });
        Some(())
    }

    /// One instruction; false after the last one.
    fn step(&mut self) -> Option<bool> {
        match self.take(1)?[0] {
            b'.' => return Some(false),
            // The protocol and the length of a frame say nothing new.
            0x80 => drop(self.take(1)?),
            0x95 => drop(self.take(8)?),
            b'(' => self.marks.push(self.stack.len()),
            b'0' => drop(self.stack.pop()?),
            b'1' => drop(self.marked()?),
            b'2' => self.stack.push(*self.stack.last()?),
            b'N' | 0x88 | 0x89 => self.push(Node::Other),
            b'K' => {
                let n = self.number(1)?;
                self.push(Node::Int(n as i64));
            }
            b'M' => {
                let n = self.number(2)?;
                self.push(Node::Int(n as i64));
            }
            b'J' => {
                let n = self.number(4)?;
                self.push(Node::Int(i64::from(n as u32 as i32)));
            }
            // A whole number of any length. None that long is needed.
            0x8a | b'C' | b'U' => self.skip(1)?,
            0x8b | b'B' | b'T' => self.skip(4)?,
            0x8e | 0x96 => self.skip(8)?,
            b'G' => {
                let bits = self.number(8)?.swap_bytes();
                self.push(Node::Float(f64::from_bits(bits)));
            }
            0x8c => self.text(1)?,
            b'X' => self.text(4)?,
            0x8d => self.text(8)?,
            b']' | b')' | 0x8f => self.push(Node::List(Vec::new())),
            b'}' => self.push(Node::Dict(Vec::new())),
            b't' | b'l' | 0x91 => {
                let list = self.marked()?;
                self.push(Node::List(list));
            }
            b'd' => {
                let list = self.marked()?;
                self.push(Node::Dict(pairs(&list).collect()));
            }
            n @ 0x85..=0x87 => {
                let list = self.last(usize::from(n - 0x84))?;
                self.push(Node::List(list));
            }
            b'a' => {
                let one = self.last(1)?;
                self.append(one)?;
            }
            b'e' | 0x90 => {
                let more = self.marked()?;
                self.append(more)?;
            }
            b's' => {
                let pair = self.last(2)?;
                self.set(&pair)?;
            }
            b'u' => {
                let more = self.marked()?;
                self.set(&more)?;
            }
            b'q' => {
                let at = self.number(1)?;
                self.remember(at)?;
            }
            b'r' => {
                let at = self.number(4)?;
                self.remember(at)?;
            }
            0x94 => self.remember(self.memo.len() as u64)?,
            b'h' => {
                let at = self.number(1)?;
                self.recall(at)?;
            }
            b'j' => {
                let at = self.number(4)?;
                self.recall(at)?;
            }
            b'c' => {
                let (module, name) = (self.line()?, self.line()?);
                self.push(Node::Global(format!("{module} {name}")));
            }
            0x93 => {
                let both = self.last(2)?;
                let [Node::Text(module), Node::Text(name)] =
                    [&self.nodes[both[0]], &self.nodes[both[1]]]
                else {
                    return None;
                };
                let global = format!("{module} {name}");
                self.push(Node::Global(global));
            }
            b'R' | 0x81 => self.call()?,
            0x92 => {
                self.stack.pop()?;
                self.call()?;
            }
            // Extra state of an object.
            b'b' => drop(self.stack.pop()?),
            b'Q' => {
                let what = self.stack.pop()?;
                self.push(Node::Outside(what));
            }
            _ => return None,
        }
        Some(true)
    }
}

/// Keys and values that stand one after another.
fn pairs(list: &[Id]) -> impl Iterator<Item = (Id, Id)> {
    list.as_chunks().0.iter().map(|[key, value]| (*key, *value))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `{"a": [1, -2, 300, 0.5], "b": (True, None)}` in protocol 2 and 5.
    const TWO: &[u8] = b"\x80\x02}q\x00(X\x01\x00\x00\x00aq\x01]q\x02(K\x01J\xfe\xff\xff\xffM\x2c\x01G?\xe0\x00\x00\x00\x00\x00\x00eX\x01\x00\x00\x00bq\x03\x88N\x86q\x04u.";
    const FIVE: &[u8] = b"\x80\x05\x95\x24\x00\x00\x00\x00\x00\x00\x00}\x94(\x8c\x01a\x94]\x94(K\x01J\xfe\xff\xff\xffM\x2c\x01G?\xe0\x00\x00\x00\x00\x00\x00e\x8c\x01b\x94\x88N\x86\x94u.";

    #[test]
    fn plain_values_are_read() {
        for bytes in [TWO, FIVE] {
            let p = Pickle::read(bytes).unwrap();
            let Node::List(a) = p.node(p.get(p.root(), "a").unwrap()) else {
                panic!("a is a list");
            };
            let a: Vec<&Node> = a.iter().map(|id| p.node(*id)).collect();
            let half = Node::Float(0.5);
            assert_eq!(a, [&Node::Int(1), &Node::Int(-2), &Node::Int(300), &half]);
            assert!(p.get(p.root(), "b").is_some());
            assert_eq!(p.get(p.root(), "c"), None);
        }
    }

    #[test]
    fn a_call_is_noted_and_not_made() {
        // os.system("echo hi")
        let p = Pickle::read(b"\x80\x02cos\nsystem\nX\x07\x00\x00\x00echo hi\x85R.").unwrap();
        let Node::Call(what, with) = p.node(p.root()) else {
            panic!("a call");
        };
        assert_eq!(p.node(*what), &Node::Global("os system".into()));
        assert!(matches!(p.node(*with), Node::List(l) if l.len() == 1));
    }

    #[test]
    fn a_broken_pickle_is_not_a_panic() {
        for n in 0..TWO.len() {
            assert!(Pickle::read(&TWO[..n]).is_none(), "{n}");
        }
        for bytes in [
            &b"."[..],
            b"0.",
            b"e.",
            b"R.",
            b"h\x05.",
            b"((ttt.",
            b"X\xff\xff\xff\xffa.",
            b"\x8d\xff\xff\xff\xff\xff\xff\xff\xffa.",
            b"i.",
        ] {
            assert!(Pickle::read(bytes).is_none(), "{bytes:?}");
        }
        // Every byte once with another value: an answer, whatever it is.
        for i in 0..TWO.len() {
            for b in 0..=255 {
                let mut bytes = TWO.to_vec();
                bytes[i] = b;
                if let Some(p) = Pickle::read(&bytes) {
                    p.get(p.root(), "a");
                }
            }
        }
    }

    #[test]
    fn a_deep_tower_is_read_and_dropped() {
        let bytes = [vec![b')'], vec![0x85; 200_000], vec![b'.']].concat();
        assert!(Pickle::read(&bytes).is_some());
    }
}
