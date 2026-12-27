//! The model file: both networks, their alphabet and their measures.
//!
//! All numbers are little endian: the four bytes `FCHW`, the format version
//! (`u32`), the length of the header (`u32`), the header as JSON
//! ([`Header`]), the numbers of every tensor row by row (`f32` or `f16`),
//! and the sha256 of everything before it. `tools/model.py`
//! writes it. Another model in this format can take its place.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};

use crate::kernel::Panels;
use crate::reader::PASS;

const MAGIC: &[u8; 4] = b"FCHW";
const FORMAT_VERSION: u32 = 1;
const SUM_BYTES: usize = 32;
/// No pen step of a real model is near this.
const LARGEST_MEASURE: f32 = 1e6;
const HEIGHTS: std::ops::RangeInclusive<f64> = 1e-3..=1e9;

/// The most layers of the network that reads. The models of Ductus have 3.
pub(crate) const MAX_READER_LAYERS: usize = 16;

/// Why a model file cannot be used.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ModelError {
    /// Not a model file at all.
    #[error("this is not a handwriting model")]
    NotAModel,
    /// The file has this format version, which is too new.
    #[error("the handwriting model has format {0}, which needs a newer version of this program")]
    Newer(u32),
    /// The checksum or the numbers are wrong.
    #[error("the handwriting model is damaged")]
    Damaged,
    /// Something is missing or has the wrong size.
    #[error("the handwriting model is incomplete: {0}")]
    Incomplete(String),
    /// Not a `.pth` file from Ductus.
    #[error("this is not a model made with Ductus")]
    NotACheckpoint,
    /// The network that reads was given in place of the one that writes.
    #[error("this model only reads handwriting, the one that writes it is needed")]
    ReadsOnly,
    /// The network that writes was given in place of the one that reads.
    #[error("this model only writes handwriting, the one that reads it is needed")]
    WritesOnly,
    /// The two networks do not have the same alphabet.
    #[error("this model knows other characters than the one it should work with")]
    OtherCharacters,
}

/// What a model says about itself.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct Header {
    pub name: String,
    pub dtype: Dtype,
    /// The characters the networks know, in the order of their numbers.
    pub alphabet: String,
    /// Mean and standard deviation of a pen step, x and y: the networks
    /// count in standard units.
    pub mean: [f32; 2],
    pub std: [f32; 2],
    /// The height of a capital letter and of an x, in the units after
    /// `mean` and `std`; 0 while they are not measured.
    pub cap_height: f64,
    pub x_height: f64,
    pub hidden: usize,
    pub mixtures: usize,
    pub attention: usize,
    pub reader_hidden: usize,
    pub reader_layers: usize,
    /// A try with a score below this can be read well. A file without it
    /// has the usual limit.
    #[serde(
        default = "usual_pass",
        deserialize_with = "pass_or_nan",
        skip_serializing_if = "is_usual_pass"
    )]
    pub pass: f32,
    pub tensors: Vec<Entry>,
}

fn usual_pass() -> f32 {
    PASS
}

/// The usual limit is left out, so such a file stays as it was before models
/// had their own.
fn is_usual_pass(pass: &f32) -> bool {
    *pass == PASS
}

/// JSON has no NaN and writes `null` for it, which is refused like any other
/// senseless limit.
fn pass_or_nan<'de, D: Deserializer<'de>>(from: D) -> Result<f32, D::Error> {
    Ok(Option::deserialize(from)?.unwrap_or(f32::NAN))
}

/// Whether a score can be held against this limit. Above 1 a try with a mark
/// in a wrong place could cost less than one that passes.
fn is_limit(pass: f32) -> bool {
    pass > 0.0 && pass <= 1.0
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Dtype {
    F32,
    F16,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct Entry {
    name: String,
    shape: Vec<usize>,
    /// Where its numbers start, in bytes after the header.
    offset: usize,
}

/// A matrix, stored row by row. A vector has one column.
#[derive(Debug, Clone)]
pub(crate) struct Tensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

/// The two networks, ready to write.
pub struct Model {
    header: Header,
    alphabet: Vec<char>,
    /// The weights, laid out as the networks use them.
    weights: HashMap<String, Panels>,
    biases: HashMap<String, Vec<f32>>,
}

/// Only its name: the networks have millions of numbers.
impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("name", &self.header.name)
            .finish_non_exhaustive()
    }
}

impl Model {
    /// Reads a model file. Every tensor the networks need is checked here,
    /// so writing never fails for a missing one.
    pub fn from_bytes(bytes: &[u8]) -> Result<Model, ModelError> {
        let number = |at: usize| {
            let four = bytes.get(at..at + 4)?;
            Some(u32::from_le_bytes(four.try_into().ok()?))
        };
        if !bytes.starts_with(MAGIC) {
            return Err(ModelError::NotAModel);
        }
        let version = number(4).ok_or(ModelError::Damaged)?;
        if version > FORMAT_VERSION {
            return Err(ModelError::Newer(version));
        }
        let end = bytes
            .len()
            .checked_sub(SUM_BYTES)
            .ok_or(ModelError::Damaged)?;
        if Sha256::digest(&bytes[..end])[..] != bytes[end..] {
            return Err(ModelError::Damaged);
        }
        let header_end = number(8)
            .and_then(|n| 12_usize.checked_add(n as usize))
            .filter(|n| *n <= end)
            .ok_or(ModelError::Damaged)?;
        let header: Header = serde_json::from_slice(&bytes[12..header_end])
            .map_err(|e| ModelError::Incomplete(e.to_string()))?;
        if !is_limit(header.pass) {
            return Err(ModelError::Damaged);
        }
        let body = &bytes[header_end..end];
        let needed = header.needed()?;
        let sizes = needed.iter().map(|(_, r, c)| (*r, *c, header.dtype));
        fits(sizes, body.len() as u64)?;
        let listed = header.clone();
        Model::assemble(header, |name, rows, cols| {
            listed
                .tensors
                .iter()
                .find(|e| e.name == name)
                .filter(|e| e.shape == [rows, cols] || (cols == 1 && e.shape == [rows]))
                .and_then(|e| listed.dtype.read(body, e.offset, rows * cols))
                .ok_or_else(|| ModelError::Incomplete(name.to_owned()))
        })
    }

    /// A model from its header and `find`, which gives the numbers of a
    /// tensor by its name, rows and columns.
    pub(crate) fn assemble(
        header: Header,
        mut find: impl FnMut(&str, usize, usize) -> Result<Vec<f32>, ModelError>,
    ) -> Result<Model, ModelError> {
        let alphabet: Vec<char> = header.alphabet.chars().collect();
        let (mut weights, mut biases) = (HashMap::new(), HashMap::new());
        for (name, rows, cols) in header.needed()? {
            let data = find(&name, rows, cols)?;
            if data.iter().any(|v| !v.is_finite()) {
                return Err(ModelError::Incomplete(format!("{name} has no number")));
            }
            if name.contains("bias") {
                biases.insert(name, data);
            } else {
                weights.insert(name, Panels::new(&Tensor { rows, cols, data }));
            }
        }
        Ok(Model {
            header,
            alphabet,
            weights,
            biases,
        })
    }

    /// The heights of a capital and of an x, 0 while they are not measured.
    pub fn heights(&self) -> (f64, f64) {
        (self.header.cap_height, self.header.x_height)
    }

    pub(crate) fn with_heights(mut self, cap_height: f64, x_height: f64) -> Model {
        self.header.cap_height = cap_height;
        self.header.x_height = x_height;
        self
    }

    /// The model as a file for [`Model::from_bytes`].
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut body = Vec::new();
        let mut tensors = Vec::new();
        for (name, rows, cols) in self.header.tensors(self.alphabet.len()) {
            let offset = body.len();
            body.extend(self.numbers(&name).iter().flat_map(|v| v.to_le_bytes()));
            tensors.push(Entry {
                name,
                shape: vec![rows, cols],
                offset,
            });
        }
        let header = Header {
            dtype: Dtype::F32,
            tensors,
            ..self.header.clone()
        };
        let text = serde_json::to_vec(&header).expect("a header is plain JSON");
        let mut out = MAGIC.to_vec();
        out.extend(FORMAT_VERSION.to_le_bytes());
        out.extend((text.len() as u32).to_le_bytes());
        out.extend(text);
        out.extend(body);
        let sum = Sha256::digest(&out);
        out.extend(sum);
        out
    }

    /// The name of the model, from its file.
    pub fn name(&self) -> &str {
        &self.header.name
    }

    /// The characters the networks know.
    pub fn alphabet(&self) -> &[char] {
        &self.alphabet
    }

    /// A try with a score below this can be read well.
    pub(crate) fn pass(&self) -> f32 {
        self.header.pass
    }

    #[cfg(any(test, feature = "train"))]
    pub(crate) fn with_pass(mut self, pass: f32) -> Model {
        debug_assert!(is_limit(pass), "{pass}");
        self.header.pass = pass;
        self
    }

    /// The model under a new name, for a hand with this mean and standard
    /// deviation of a pen step.
    #[cfg(feature = "train")]
    pub(crate) fn with_hand(
        mut self,
        name: &str,
        mean: [f32; 2],
        std: [f32; 2],
    ) -> Result<Model, ModelError> {
        self.header.name = name.to_owned();
        self.header.mean = mean;
        self.header.std = std;
        self.header.needed()?;
        Ok(self)
    }

    pub(crate) fn header(&self) -> &Header {
        &self.header
    }

    /// One of the weights [`Header::needed`] names.
    pub(crate) fn weight(&self, name: &str) -> &Panels {
        &self.weights[name]
    }

    /// One of the biases it names.
    pub(crate) fn bias(&self, name: &str) -> &[f32] {
        &self.biases[name]
    }

    /// The numbers of any tensor it names, row by row.
    pub(crate) fn numbers(&self, name: &str) -> Vec<f32> {
        match self.weights.get(name) {
            Some(weight) => weight.numbers(),
            None => self.bias(name).to_vec(),
        }
    }
}

impl Header {
    fn check(&self, alphabet: &[char]) -> Result<(), String> {
        let sizes = [
            self.hidden,
            self.mixtures,
            self.attention,
            self.reader_hidden,
        ];
        if sizes.iter().any(|n| !(1..=4096).contains(n))
            || !(1..=MAX_READER_LAYERS).contains(&self.reader_layers)
        {
            return Err("a size is out of range".into());
        }
        let different: HashSet<&char> = alphabet.iter().collect();
        if alphabet.is_empty() || alphabet.len() > 4096 || different.len() != alphabet.len() {
            return Err("the alphabet is empty or names a character twice".into());
        }
        let sane = |v: &f32| v.abs() <= LARGEST_MEASURE;
        let finite = self.mean.iter().chain(&self.std).all(sane);
        let heights = [self.cap_height, self.x_height];
        if !finite
            || self.std.iter().any(|v| *v <= 0.0)
            || heights.iter().any(|v| *v != 0.0 && !HEIGHTS.contains(v))
        {
            return Err("a measure is out of range".into());
        }
        Ok(())
    }

    /// Every tensor the networks use, with its rows and columns, when the
    /// header makes sense.
    pub(crate) fn needed(&self) -> Result<Vec<(String, usize, usize)>, ModelError> {
        let alphabet: Vec<char> = self.alphabet.chars().collect();
        self.check(&alphabet).map_err(ModelError::Incomplete)?;
        Ok(self.tensors(alphabet.len()))
    }

    /// The same for a header that was checked and has this many `letters`.
    fn tensors(&self, letters: usize) -> Vec<(String, usize, usize)> {
        let mut out = Vec::new();
        let mut cell = |prefix: &str, suffix: &str, input: usize, hidden: usize| {
            for (part, cols) in [
                ("weight_ih", input),
                ("weight_hh", hidden),
                ("bias_ih", 1),
                ("bias_hh", 1),
            ] {
                out.push((format!("{prefix}.{part}{suffix}"), 4 * hidden, cols));
            }
        };
        let h = self.hidden;
        cell("writer.lstm1", "", 3 + letters, h);
        cell("writer.lstm2", "", 3 + letters + h, h);
        let r = self.reader_hidden;
        for layer in 0..self.reader_layers {
            let input = if layer == 0 { 3 } else { 2 * r };
            cell("reader.lstm", &format!("_l{layer}"), input, r);
            cell("reader.lstm", &format!("_l{layer}_reverse"), input, r);
        }
        for (layer, rows, cols) in [
            ("writer.window_layer", 3 * self.attention, h),
            ("writer.output_layer", 1 + 6 * self.mixtures, 2 * h),
            ("reader.fc", letters + 1, 2 * r),
        ] {
            out.push((format!("{layer}.weight"), rows, cols));
            out.push((format!("{layer}.bias"), rows, 1));
        }
        out
    }
}

/// Refuses tensors (rows, columns and kind of number) that together have more
/// bytes than the `held` ones of their file. Several may name the same bytes,
/// and each is copied, so a small file could fill the memory.
pub(crate) fn fits(
    tensors: impl IntoIterator<Item = (usize, usize, Dtype)>,
    held: u64,
) -> Result<(), ModelError> {
    let sum = tensors
        .into_iter()
        .try_fold(0_u64, |sum, (rows, cols, dtype)| {
            let count = (rows as u64).checked_mul(cols as u64)?;
            sum.checked_add(count.checked_mul(dtype.size() as u64)?)
        });
    match sum {
        Some(sum) if sum <= held => Ok(()),
        _ => Err(ModelError::Damaged),
    }
}

impl Dtype {
    /// The bytes of one number.
    pub(crate) fn size(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::F16 => 2,
        }
    }

    /// `count` numbers from `offset` on, or `None` when they are not all there.
    pub(crate) fn read(self, body: &[u8], offset: usize, count: usize) -> Option<Vec<f32>> {
        let end = offset.checked_add(count.checked_mul(self.size())?)?;
        let part = body.get(offset..end)?;
        Some(match self {
            Dtype::F32 => part
                .as_chunks()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            Dtype::F16 => part
                .as_chunks()
                .0
                .iter()
                .map(|b| widen(u16::from_le_bytes(*b)))
                .collect(),
        })
    }
}

/// A half precision number as `f32`, exactly.
fn widen(half: u16) -> f32 {
    let sign = if half & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((half >> 10) & 0x1f);
    let fraction = f32::from(half & 0x3ff);
    sign * match exponent {
        0 => fraction * 2_f32.powi(-24),
        31 if fraction == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1024.0 + fraction) * 2_f32.powi(exponent - 25),
    }
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;

    const TINY: &[u8] = include_bytes!("../tests/fixtures/tiny.fchw");

    /// The tiny model with its header text changed and signed again.
    fn with_header(edit: impl Fn(&mut serde_json::Value)) -> Vec<u8> {
        let len = u32::from_le_bytes(TINY[8..12].try_into().unwrap()) as usize;
        let mut header: serde_json::Value = serde_json::from_slice(&TINY[12..12 + len]).unwrap();
        edit(&mut header);
        let text = serde_json::to_vec(&header).unwrap();
        let mut out = TINY[..8].to_vec();
        out.extend((text.len() as u32).to_le_bytes());
        out.extend(text);
        out.extend(&TINY[12 + len..TINY.len() - 32]);
        sign(out)
    }

    fn sign(mut bytes: Vec<u8>) -> Vec<u8> {
        let sum = Sha256::digest(&bytes);
        bytes.extend(sum);
        bytes
    }

    #[test]
    fn debug_shows_no_numbers() {
        let text = format!("{:?}", crate::testing::tiny());
        assert!(text.contains("name") && text.len() < 100, "{text}");
    }

    #[test]
    fn the_tiny_model_loads() {
        let m = Model::from_bytes(TINY).unwrap();
        assert_eq!(m.name(), "tiny");
        assert_eq!(m.alphabet(), [' ', 'a', 'b', 'c', '.']);
        assert_eq!(m.numbers("writer.lstm1.weight_ih").len(), 32 * 8);
        assert_eq!(m.bias("reader.fc.bias").len(), 6);
        assert_eq!(m.header().x_height, 4.0);
    }

    #[test]
    fn a_flipped_byte_is_damaged() {
        let mut bytes = TINY.to_vec();
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        assert_eq!(Model::from_bytes(&bytes).err(), Some(ModelError::Damaged));
    }

    #[test]
    fn a_cut_file_is_not_a_panic() {
        for n in (0..200).chain([TINY.len() - 1]) {
            assert!(Model::from_bytes(&TINY[..n]).is_err(), "{n}");
        }
        // The numbers are cut, but the sum fits.
        let body = TINY.len() - 32;
        for n in (0..200).chain([body - 1]) {
            assert!(Model::from_bytes(&sign(TINY[..n].to_vec())).is_err(), "{n}");
        }
    }

    #[test]
    fn another_file_is_not_a_model() {
        let found = Model::from_bytes(b"%PDF-1.7 and then some more bytes to be long enough");
        assert_eq!(found.err(), Some(ModelError::NotAModel));
    }

    #[test]
    fn a_newer_format_says_so() {
        let mut bytes = TINY[..TINY.len() - 32].to_vec();
        bytes[4] = 2;
        let found = Model::from_bytes(&sign(bytes));
        assert_eq!(found.err(), Some(ModelError::Newer(2)));
    }

    #[test]
    fn a_missing_or_misshaped_tensor_is_named() {
        let missing = with_header(|h| {
            h["tensors"].as_array_mut().unwrap().remove(0);
        });
        let misshaped = with_header(|h| h["tensors"][1]["shape"] = serde_json::json!([32, 7]));
        let outside = with_header(|h| h["tensors"][2]["offset"] = serde_json::json!(u64::MAX - 3));
        let name = |b: &[u8]| match Model::from_bytes(b).err() {
            Some(ModelError::Incomplete(name)) => name,
            other => panic!("{other:?}"),
        };
        assert_eq!(name(&missing), "writer.lstm1.weight_ih");
        assert_eq!(name(&misshaped), "writer.lstm1.weight_hh");
        assert_eq!(name(&outside), "writer.lstm1.bias_ih");
    }

    #[test]
    fn tensors_that_share_their_numbers_are_refused() {
        // 16 layers that all lie at the start of the file.
        let layers = |count: usize| {
            with_header(|h| {
                h["reader_layers"] = count.into();
                let mut header: Header = serde_json::from_value(h.clone()).unwrap();
                header.tensors.clear();
                let all = header.tensors(5).into_iter();
                let tensors = all.map(|(name, rows, cols)| Entry {
                    name,
                    shape: vec![rows, cols],
                    offset: 0,
                });
                h["tensors"] = serde_json::to_value(tensors.collect::<Vec<_>>()).unwrap();
            })
        };
        assert_eq!(
            Model::from_bytes(&layers(16)).err(),
            Some(ModelError::Damaged)
        );
        let too_many = ModelError::Incomplete("a size is out of range".into());
        assert_eq!(Model::from_bytes(&layers(17)).err(), Some(too_many));
    }

    #[test]
    fn the_sum_of_the_tensors_cannot_overflow() {
        assert_eq!(fits([(2, 3, Dtype::F32), (4, 1, Dtype::F16)], 32), Ok(()));
        let more = fits([(2, 3, Dtype::F32), (4, 1, Dtype::F16)], 31);
        assert_eq!(more, Err(ModelError::Damaged));
        for huge in [
            [(usize::MAX, usize::MAX, Dtype::F32); 2],
            [(1 << 31, 1 << 30, Dtype::F32); 2],
        ] {
            assert_eq!(fits(huge, u64::MAX), Err(ModelError::Damaged));
        }
    }

    #[test]
    fn a_senseless_header_is_refused() {
        for bytes in [
            with_header(|h| h["std"] = serde_json::json!([0.0, 1.0])),
            with_header(|h| h["alphabet"] = "".into()),
            with_header(|h| h["alphabet"] = "abca ".into()),
            with_header(|h| h["hidden"] = serde_json::json!(4_000_000_000_u32)),
            with_header(|h| h["dtype"] = "f8".into()),
        ] {
            assert!(matches!(
                Model::from_bytes(&bytes).err(),
                Some(ModelError::Incomplete(_))
            ));
        }
    }

    #[test]
    fn numbers_that_are_none_are_refused() {
        for bad in [f32::NAN, f32::INFINITY] {
            let mut bytes = TINY[..TINY.len() - 32].to_vec();
            let at = bytes.len() - 4;
            bytes[at..].copy_from_slice(&bad.to_le_bytes());
            let found = Model::from_bytes(&sign(bytes)).err();
            assert!(matches!(found, Some(ModelError::Incomplete(_))), "{bad}");
        }
        let far = with_header(|h| h["mean"] = serde_json::json!([1e30, 0.0]));
        assert!(Model::from_bytes(&far).is_err());
    }

    #[test]
    fn a_saved_model_is_the_same_model() {
        let m = Model::from_bytes(TINY).unwrap();
        let again = Model::from_bytes(&m.to_bytes()).unwrap();
        assert_eq!(again.to_bytes(), m.to_bytes());
        assert_eq!(again.name(), "tiny");
        assert_eq!(again.alphabet(), m.alphabet());
        assert_eq!(again.header().std, m.header().std);
        assert_eq!(again.header().cap_height, 6.0);
        for (name, _, _) in m.header().needed().unwrap() {
            assert_eq!(again.numbers(&name), m.numbers(&name), "{name}");
        }
    }

    #[test]
    fn an_old_file_has_the_usual_limit() {
        assert_eq!(Model::from_bytes(TINY).unwrap().pass(), 0.15);
    }

    #[test]
    fn the_limit_survives_saving() {
        for limit in [0.4, 1.0] {
            let bytes = crate::testing::tiny().with_pass(limit).to_bytes();
            assert_eq!(Model::from_bytes(&bytes).unwrap().pass(), limit);
        }
    }

    #[test]
    fn the_usual_limit_is_not_written() {
        let bytes = crate::testing::tiny().to_bytes();
        let len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&bytes[12..12 + len]).unwrap();
        assert_eq!(header.get("pass"), None);
    }

    #[test]
    fn a_senseless_limit_is_refused() {
        // JSON has no NaN: a saved one is `null`.
        for limit in [f64::NAN, 0.0, -0.15, 1.01, 5.0, 1e39] {
            let bytes = with_header(|h| h["pass"] = serde_json::json!(limit));
            let found = Model::from_bytes(&bytes).err();
            assert_eq!(found, Some(ModelError::Damaged), "{limit}");
        }
    }

    #[test]
    fn f16_widens_exactly() {
        for (bits, value) in [
            (0x3c00, 1.0),
            (0xc100, -2.5),
            (0x0000, 0.0),
            (0x7bff, 65504.0),
            (0x0001, 5.960_464_5e-8),
            (0x03ff, 6.097_555e-5),
        ] {
            assert_eq!(widen(bits), value, "{bits:#06x}");
        }
        assert!(widen(0x7c01).is_nan());
        assert_eq!(widen(0xfc00), f32::NEG_INFINITY);
    }
}
