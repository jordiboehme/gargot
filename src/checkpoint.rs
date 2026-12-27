//! Reads the networks Ductus saves (`.pth`): a zip archive with a pickle
//! that names the tensors, and one file of plain numbers per tensor.

use std::io::{Cursor, Read};

use zip::ZipArchive;

use crate::model::{Dtype, Header, MAX_READER_LAYERS, Model, ModelError, fits};
use crate::pickle::{Id, Node, Pickle};
use crate::reader::PASS;

/// Hundreds of times what a list of tensors needs. The values take many
/// times the memory of their bytes.
const MAX_PICKLE_BYTES: u64 = 2 << 20;

impl Model {
    /// A model that writes with the network of a Ductus file, such as the
    /// one `./ductus mine` makes, and reads with the network of this one.
    /// It has no letter heights yet.
    pub fn with_writer(&self, name: &str, writer: &[u8]) -> Result<Model, ModelError> {
        let mut writer = Checkpoint::writer(writer)?;
        let header = Header {
            reader_hidden: self.header().reader_hidden,
            reader_layers: self.header().reader_layers,
            ..writer.header(name)?
        };
        if header.alphabet.chars().ne(self.alphabet().iter().copied()) {
            return Err(ModelError::OtherCharacters);
        }
        writer.check_size(&header, "writer.")?;
        Model::assemble(header, |name, rows, cols| {
            match name.strip_prefix("writer.") {
                Some(name) => writer.tensor(name, rows, cols),
                None => Ok(self.numbers(name)),
            }
        })
    }

    /// The same from two Ductus files, one that writes and one that reads.
    pub fn from_checkpoints(name: &str, writer: &[u8], reader: &[u8]) -> Result<Model, ModelError> {
        let mut writer = Checkpoint::writer(writer)?;
        let mut reader = Checkpoint::reader(reader)?;
        if reader.alphabet()? != writer.alphabet()? {
            return Err(ModelError::OtherCharacters);
        }
        // One more than allowed is enough to refuse it.
        let layers = (0..=MAX_READER_LAYERS)
            .take_while(|n| reader.find(&format!("lstm.weight_ih_l{n}")).is_some());
        let header = Header {
            reader_layers: layers.count(),
            reader_hidden: reader.shape("lstm.weight_hh_l0")?[1],
            ..writer.header(name)?
        };
        writer.check_size(&header, "writer.")?;
        reader.check_size(&header, "reader.")?;
        Model::assemble(header, |name, rows, cols| match name.split_once('.') {
            Some(("writer", name)) => writer.tensor(name, rows, cols),
            Some((_, name)) => reader.tensor(name, rows, cols),
            None => Err(ModelError::Incomplete(name.to_owned())),
        })
    }
}

/// An opened Ductus file.
struct Checkpoint<'a> {
    archive: ZipArchive<Cursor<&'a [u8]>>,
    /// The folder everything lies in.
    folder: String,
    values: Pickle,
    /// The dictionary of the tensors.
    state: Id,
    /// How long the file is.
    bytes: u64,
}

/// Where the numbers of a tensor lie.
struct Stored {
    dtype: Dtype,
    file: String,
    offset: usize,
    shape: Vec<usize>,
}

impl<'a> Checkpoint<'a> {
    /// A file with a network that writes.
    fn writer(bytes: &'a [u8]) -> Result<Self, ModelError> {
        let file = Self::open(bytes)?;
        if !file.writes() && file.reads() {
            return Err(ModelError::ReadsOnly);
        }
        Ok(file)
    }

    /// A file with a network that reads.
    fn reader(bytes: &'a [u8]) -> Result<Self, ModelError> {
        let file = Self::open(bytes)?;
        if !file.reads() && file.writes() {
            return Err(ModelError::WritesOnly);
        }
        Ok(file)
    }

    fn writes(&self) -> bool {
        self.find("lstm1.weight_ih").is_some()
    }

    fn reads(&self) -> bool {
        self.find("lstm.weight_ih_l0").is_some()
    }

    fn open(bytes: &'a [u8]) -> Result<Self, ModelError> {
        Self::try_open(bytes).ok_or(ModelError::NotACheckpoint)
    }

    fn try_open(bytes: &'a [u8]) -> Option<Self> {
        let mut archive = ZipArchive::new(Cursor::new(bytes)).ok()?;
        let folder = archive
            .file_names()
            .filter_map(Result::ok)
            .find_map(|n| n.strip_suffix("/data.pkl").map(str::to_owned))?;
        // Packed, a small file could hold a very long one.
        let most = MAX_PICKLE_BYTES.min(bytes.len() as u64);
        let pickle = entry(&mut archive, &format!("{folder}/data.pkl"), most)?;
        let values = Pickle::read(&pickle)?;
        let state = values.get(values.root(), "model_state")?;
        Some(Self {
            archive,
            folder,
            values,
            state,
            bytes: bytes.len() as u64,
        })
    }

    /// What the file says about its writing network.
    fn header(&self, name: &str) -> Result<Header, ModelError> {
        Ok(Header {
            name: name.to_owned(),
            dtype: Dtype::F32,
            alphabet: self.alphabet()?,
            mean: self.pair("mean")?,
            std: self.pair("std")?,
            cap_height: 0.0,
            x_height: 0.0,
            hidden: self.shape("lstm1.weight_hh")?[1],
            mixtures: self.shape("output_layer.weight")?[0].saturating_sub(1) / 6,
            attention: self.shape("window_layer.weight")?[0] / 3,
            reader_hidden: 0,
            reader_layers: 0,
            pass: PASS,
            tensors: Vec::new(),
        })
    }

    fn value(&self, key: &str) -> Result<&Node, ModelError> {
        let id = self.values.get(self.values.root(), key);
        id.map(|id| self.values.node(id))
            .ok_or_else(|| ModelError::Incomplete(key.to_owned()))
    }

    /// The characters in the order of their numbers.
    fn alphabet(&self) -> Result<String, ModelError> {
        let letters = || {
            let Node::Dict(pairs) = self.value("char_to_idx").ok()? else {
                return None;
            };
            let mut out = vec![None; pairs.len()];
            for (letter, number) in pairs {
                let (Node::Text(letter), Node::Int(number)) =
                    (self.values.node(*letter), self.values.node(*number))
                else {
                    return None;
                };
                let mut chars = letter.chars();
                let (Some(c), None) = (chars.next(), chars.next()) else {
                    return None;
                };
                *out.get_mut(usize::try_from(*number).ok()?)? = Some(c);
            }
            out.into_iter().collect()
        };
        letters().ok_or_else(|| ModelError::Incomplete("char_to_idx".into()))
    }

    /// Two numbers, one for x and one for y.
    fn pair(&self, key: &str) -> Result<[f32; 2], ModelError> {
        let number = |id: &Id| match self.values.node(*id) {
            Node::Float(v) => Some(*v as f32),
            Node::Int(v) => Some(*v as f32),
            _ => None,
        };
        let pair = match self.value(key)? {
            Node::List(l) if l.len() == 2 => number(&l[0]).zip(number(&l[1])),
            _ => None,
        };
        let (x, y) = pair.ok_or_else(|| ModelError::Incomplete(key.to_owned()))?;
        Ok([x, y])
    }

    /// Where a tensor lies, when the file has it as plain rows of numbers.
    fn find(&self, name: &str) -> Option<Stored> {
        let node = |id: Id| self.values.node(id);
        let call = |id: Id| match node(id) {
            Node::Call(what, with) => match (node(*what), node(*with)) {
                (Node::Global(what), Node::List(with)) => Some((what.as_str(), with)),
                _ => None,
            },
            _ => None,
        };
        let numbers = |id: Id| match node(id) {
            Node::List(l) => l
                .iter()
                .map(|n| match node(*n) {
                    Node::Int(n) => usize::try_from(*n).ok(),
                    _ => None,
                })
                .collect::<Option<Vec<usize>>>(),
            _ => None,
        };
        let mut found = call(self.values.get(self.state, name)?)?;
        // A tensor that can be trained is wrapped once more.
        if found.0 == "torch._utils _rebuild_parameter" {
            found = call(*found.1.first()?)?;
        }
        let ("torch._utils _rebuild_tensor_v2", [storage, offset, shape, steps, ..]) =
            (found.0, &found.1[..])
        else {
            return None;
        };
        let Node::Outside(storage) = node(*storage) else {
            return None;
        };
        let Node::List(storage) = node(*storage) else {
            return None;
        };
        let (Node::Global(kind), Node::Text(file)) =
            (node(*storage.get(1)?), node(*storage.get(2)?))
        else {
            return None;
        };
        let dtype = match kind.as_str() {
            "torch FloatStorage" => Dtype::F32,
            "torch HalfStorage" => Dtype::F16,
            _ => return None,
        };
        let Node::Int(offset) = node(*offset) else {
            return None;
        };
        let (shape, steps) = (numbers(*shape)?, numbers(*steps)?);
        let mut step = 1_usize;
        for (size, found) in shape.iter().zip(&steps).rev() {
            if *size != 1 && *found != step {
                return None;
            }
            step = step.checked_mul(*size)?;
        }
        Some(Stored {
            dtype,
            file: file.clone(),
            offset: usize::try_from(*offset).ok()?,
            shape: (steps.len() == shape.len()).then_some(shape)?,
        })
    }

    /// The rows and columns of a matrix.
    fn shape(&self, name: &str) -> Result<[usize; 2], ModelError> {
        self.find(name)
            .and_then(|t| t.shape.try_into().ok())
            .ok_or_else(|| ModelError::Incomplete(name.to_owned()))
    }

    /// Refuses a file whose tensors, those of `header` that start with
    /// `prefix`, have more bytes than the file: they share their numbers, and
    /// each would be copied. Ductus does not pack its files, so a real one is
    /// always larger than its tensors.
    fn check_size(&self, header: &Header, prefix: &str) -> Result<(), ModelError> {
        let needed = header.needed()?;
        // One that is missing is named later.
        let own = needed.iter().filter_map(|(name, rows, cols)| {
            let stored = self.find(name.strip_prefix(prefix)?)?;
            Some((*rows, *cols, stored.dtype))
        });
        fits(own, self.bytes)
    }

    fn tensor(&mut self, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>, ModelError> {
        let stored = self
            .find(name)
            .filter(|t| t.shape == [rows, cols] || (cols == 1 && t.shape == [rows]))
            .ok_or_else(|| ModelError::Incomplete(name.to_owned()))?;
        let path = format!("{}/data/{}", self.folder, stored.file);
        // No number of a file lies in more bytes than the file has.
        let most = self.bytes;
        entry(&mut self.archive, &path, most)
            .and_then(|b| {
                let size = stored.dtype.size();
                let from = stored.offset.checked_mul(size)?;
                stored.dtype.read(&b, from, rows * cols)
            })
            .ok_or(ModelError::Damaged)
    }
}

/// The bytes of an entry with at most `most` bytes.
fn entry(archive: &mut ZipArchive<Cursor<&[u8]>>, name: &str, most: u64) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let file = archive.by_name(name).ok()?;
    file.take(most + 1).read_to_end(&mut out).ok()?;
    (out.len() as u64 <= most).then_some(out)
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Read, Write};

    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, ZipArchive, ZipWriter};

    use super::*;
    use crate::testing::{real_model, tiny};

    const WRITER: &[u8] = include_bytes!("../tests/fixtures/writer.pth");
    const READER: &[u8] = include_bytes!("../tests/fixtures/reader.pth");

    /// The archive with every entry passed through `edit`; `None` drops it.
    fn edited(bytes: &[u8], edit: impl Fn(&str, Vec<u8>) -> Option<Vec<u8>>) -> Vec<u8> {
        let mut from = ZipArchive::new(Cursor::new(bytes)).unwrap();
        let mut to = ZipWriter::new(Cursor::new(Vec::new()));
        let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        for i in 0..from.len() {
            let mut entry = from.by_index(i).unwrap();
            let name = entry.name().unwrap().into_owned();
            let mut data = Vec::new();
            entry.read_to_end(&mut data).unwrap();
            if let Some(data) = edit(&name, data) {
                to.start_file(name, stored).unwrap();
                to.write_all(&data).unwrap();
            }
        }
        to.finish().unwrap().into_inner()
    }

    /// The archive with `from` replaced in its pickle.
    fn with_text(bytes: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
        assert_eq!(from.len(), to.len());
        edited(bytes, |name, mut data| {
            if name.ends_with("data.pkl") {
                let at = data.windows(from.len()).position(|w| w == from).unwrap();
                data[at..at + to.len()].copy_from_slice(to);
            }
            Some(data)
        })
    }

    /// A tensor of a made-up file: name, rows, columns and the number of the
    /// storage it lies in, always at its start.
    type Made = (String, u32, u32, u32);

    /// A Ductus file with `tensors`, all zeros, and the alphabet of the tiny
    /// model. Each storage is as large as its largest tensor.
    fn made_up(tensors: &[Made]) -> Vec<u8> {
        let text = |s: &str| [b"X", &(s.len() as u32).to_le_bytes()[..], s.as_bytes()].concat();
        let int = |n: u32| [b"J", &n.to_le_bytes()[..]].concat();
        let mut pickle = [b"\x80\x02}(", &text("model_state")[..], b"}("].concat();
        let mut sizes = std::collections::BTreeMap::new();
        for (name, rows, cols, storage) in tensors {
            let size = sizes.entry(*storage).or_insert(0);
            *size = (rows * cols).max(*size);
            pickle.extend(text(name));
            pickle.extend(b"ctorch._utils\n_rebuild_tensor_v2\n((");
            pickle.extend(text("storage"));
            pickle.extend(b"ctorch\nFloatStorage\n");
            for part in [text(&storage.to_string()), text("cpu"), int(rows * cols)] {
                pickle.extend(part);
            }
            pickle.extend(b"tQ");
            pickle.extend(int(0));
            for (a, b) in [(*rows, *cols), (*cols, 1)] {
                pickle.extend([&b"("[..], &int(a), &int(b), b"t"].concat());
            }
            pickle.extend(b"tR");
        }
        pickle.extend([&b"u"[..], &text("char_to_idx"), b"}("].concat());
        for (i, c) in tiny().alphabet().iter().enumerate() {
            pickle.extend([text(&c.to_string()), int(i as u32)].concat());
        }
        pickle.extend(b"u");
        for key in ["mean", "std"] {
            pickle.extend([&text(key)[..], b"(", &int(1), &int(1), b"t"].concat());
        }
        pickle.extend(b"u.");
        let mut to = ZipWriter::new(Cursor::new(Vec::new()));
        let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        to.start_file("made/data.pkl", stored).unwrap();
        to.write_all(&pickle).unwrap();
        for (storage, size) in sizes {
            to.start_file(format!("made/data/{storage}"), stored)
                .unwrap();
            to.write_all(&vec![0; size as usize * 4]).unwrap();
        }
        to.finish().unwrap().into_inner()
    }

    /// The tensors of a network with `layers` that reads, each in a storage of
    /// its own, or all in one.
    fn made_up_reader(layers: u32, shared: bool) -> Vec<u8> {
        const HIDDEN: u32 = 16;
        let mut all: Vec<Made> = Vec::new();
        let mut add = |name: String, rows, cols| {
            let storage = if shared { 0 } else { all.len() as u32 };
            all.push((name, rows, cols, storage));
        };
        for layer in 0..layers {
            let input = if layer == 0 { 3 } else { 2 * HIDDEN };
            for end in ["", "_reverse"] {
                for (part, cols) in [
                    ("weight_ih", input),
                    ("weight_hh", HIDDEN),
                    ("bias_ih", 1),
                    ("bias_hh", 1),
                ] {
                    add(format!("lstm.{part}_l{layer}{end}"), 4 * HIDDEN, cols);
                }
            }
        }
        add("fc.weight".into(), 6, 2 * HIDDEN);
        add("fc.bias".into(), 6, 1);
        made_up(&all)
    }

    /// The same for the network that writes.
    fn made_up_writer(shared: bool) -> Vec<u8> {
        const HIDDEN: u32 = 16;
        let mut all: Vec<Made> = Vec::new();
        for (name, rows, cols) in [
            ("lstm1.weight_ih", 4 * HIDDEN, 8),
            ("lstm1.weight_hh", 4 * HIDDEN, HIDDEN),
            ("lstm1.bias_ih", 4 * HIDDEN, 1),
            ("lstm1.bias_hh", 4 * HIDDEN, 1),
            ("window_layer.weight", 6, HIDDEN),
            ("window_layer.bias", 6, 1),
            ("lstm2.weight_ih", 4 * HIDDEN, 8 + HIDDEN),
            ("lstm2.weight_hh", 4 * HIDDEN, HIDDEN),
            ("lstm2.bias_ih", 4 * HIDDEN, 1),
            ("lstm2.bias_hh", 4 * HIDDEN, 1),
            ("output_layer.weight", 13, 2 * HIDDEN),
            ("output_layer.bias", 13, 1),
        ] {
            let storage = if shared { 0 } else { all.len() as u32 };
            all.push((name.into(), rows, cols, storage));
        }
        made_up(&all)
    }

    #[test]
    fn another_writer_has_the_usual_limit_again() {
        let own = tiny().with_pass(0.4);
        assert_eq!(own.with_writer("mine", WRITER).unwrap().pass(), 0.15);
        let new = Model::from_checkpoints("mine", WRITER, READER).unwrap();
        assert_eq!(new.pass(), 0.15);
    }

    #[test]
    fn tensors_that_share_their_numbers_are_refused() {
        // Each tensor alone fits in the file, all together do not.
        let reads = |bytes: &[u8]| Model::from_checkpoints("mine", WRITER, bytes).err();
        assert_eq!(reads(&made_up_reader(16, false)), None);
        assert_eq!(reads(&made_up_reader(16, true)), Some(ModelError::Damaged));
        let writes = |bytes: &[u8]| tiny().with_writer("mine", bytes).err();
        assert_eq!(writes(&made_up_writer(false)), None);
        assert_eq!(writes(&made_up_writer(true)), Some(ModelError::Damaged));
        let both = Model::from_checkpoints("mine", &made_up_writer(true), READER).err();
        assert_eq!(both, Some(ModelError::Damaged));
    }

    #[test]
    fn a_reader_with_too_many_layers_is_refused() {
        for layers in [17, 200] {
            let found = Model::from_checkpoints("mine", WRITER, &made_up_reader(layers, false));
            let expected = ModelError::Incomplete("a size is out of range".into());
            assert_eq!(found.err(), Some(expected), "{layers}");
        }
    }

    #[test]
    fn a_pickle_larger_than_its_file_is_refused() {
        // Zeros pack well: 100 kB of them in a file of a few kB.
        let mut to = ZipWriter::new(Cursor::new(Vec::new()));
        let mut from = ZipArchive::new(Cursor::new(WRITER)).unwrap();
        for i in 0..from.len() {
            let mut entry = from.by_index(i).unwrap();
            let name = entry.name().unwrap().into_owned();
            let mut data = Vec::new();
            entry.read_to_end(&mut data).unwrap();
            if name.ends_with("data.pkl") {
                // A long text before the rest, dropped at once.
                let long = [&b"X\xa0\x86\x01\x00"[..], &[0; 100_000], b"0"].concat();
                data.splice(2..2, long);
            }
            to.start_file(name, SimpleFileOptions::default()).unwrap();
            to.write_all(&data).unwrap();
        }
        let packed = to.finish().unwrap().into_inner();
        assert!(packed.len() < 50_000);
        let found = tiny().with_writer("mine", &packed).err();
        assert_eq!(found, Some(ModelError::NotACheckpoint));
    }

    #[test]
    fn two_ductus_files_make_the_model() {
        let m = Model::from_checkpoints("mine", WRITER, READER).unwrap();
        assert_eq!(m.name(), "mine");
        assert_eq!(m.alphabet(), tiny().alphabet());
        assert_eq!(m.header().mean, tiny().header().mean);
        assert_eq!(m.header().std, tiny().header().std);
        assert_eq!((m.header().cap_height, m.header().x_height), (0.0, 0.0));
        for name in [
            "writer.lstm1.weight_ih",
            "writer.lstm2.bias_hh",
            "writer.window_layer.weight",
            "writer.output_layer.bias",
            "reader.lstm.weight_hh_l2_reverse",
            "reader.fc.weight",
        ] {
            assert_eq!(m.numbers(name), tiny().numbers(name), "{name}");
        }
    }

    #[test]
    fn a_ductus_writer_uses_the_reader_of_the_model() {
        let m = tiny().with_writer("mine", WRITER).unwrap();
        let both = Model::from_checkpoints("mine", WRITER, READER).unwrap();
        assert_eq!(m.to_bytes(), both.to_bytes());
    }

    #[test]
    fn the_wrong_file_is_named() {
        let with = |bytes: &[u8]| tiny().with_writer("mine", bytes).err();
        assert_eq!(with(READER), Some(ModelError::ReadsOnly));
        let both = |writer: &[u8], reader: &[u8]| {
            let made = Model::from_checkpoints("mine", writer, reader);
            made.err()
        };
        assert_eq!(both(WRITER, WRITER), Some(ModelError::WritesOnly));
        assert_eq!(both(READER, READER), Some(ModelError::ReadsOnly));
        let neither = with_text(READER, b"lstm.weight_ih_l0", b"lstm.weight_ih_x0");
        let found = both(WRITER, &neither);
        assert!(matches!(found, Some(ModelError::Incomplete(_))));
        assert_eq!(with(b"%PDF-1.7"), Some(ModelError::NotACheckpoint));
        assert_eq!(with(b""), Some(ModelError::NotACheckpoint));
        let other_zip = edited(WRITER, |name, data| {
            (!name.ends_with("data.pkl")).then_some(data)
        });
        assert_eq!(with(&other_zip), Some(ModelError::NotACheckpoint));
        let no_state = with_text(WRITER, b"model_state", b"model_stats");
        assert_eq!(with(&no_state), Some(ModelError::NotACheckpoint));
    }

    #[test]
    fn other_characters_are_refused() {
        // "c" is now "d".
        let other = with_text(WRITER, b"X\x01\x00\x00\x00c", b"X\x01\x00\x00\x00d");
        let found = tiny().with_writer("mine", &other).err();
        assert_eq!(found, Some(ModelError::OtherCharacters));
    }

    #[test]
    fn a_damaged_file_is_not_a_panic() {
        for n in (0..WRITER.len()).step_by(97) {
            assert!(tiny().with_writer("mine", &WRITER[..n]).is_err(), "{n}");
        }
        // Checked by the archive's own sums, or else by what it says.
        for i in (0..WRITER.len()).step_by(41) {
            let mut bytes = WRITER.to_vec();
            bytes[i] ^= 0x55;
            let _ = tiny().with_writer("mine", &bytes);
        }
        let short = edited(WRITER, |name, mut data| {
            if name.ends_with("data/0") {
                data.pop();
            }
            Some(data)
        });
        assert_eq!(
            tiny().with_writer("mine", &short).err(),
            Some(ModelError::Damaged)
        );
    }

    #[test]
    fn numbers_that_are_none_are_refused() {
        let bad = edited(WRITER, |name, mut data| {
            if name.ends_with("data/0") {
                data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
            }
            Some(data)
        });
        let found = tiny().with_writer("mine", &bad).err();
        assert!(matches!(found, Some(ModelError::Incomplete(_))));
    }

    #[test]
    #[ignore = "needs the real model in f32 and the Ductus files next to it"]
    fn the_real_ductus_files_make_the_real_model() {
        let (m, folder) = real_model();
        let read = |name: &str| std::fs::read(folder.join(name)).unwrap();
        let (writer, reader) = (read("pretrained_model.pth"), read("recognizer.pth"));
        let made = Model::from_checkpoints("ductus", &writer, &reader).unwrap();
        assert_eq!(made.alphabet(), m.alphabet());
        for name in ["writer.lstm2.weight_ih", "reader.lstm.weight_ih_l1"] {
            assert_eq!(made.numbers(name), m.numbers(name), "{name}");
        }
    }
}
