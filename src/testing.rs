//! What the tests share: the tiny model, its reference values and, for the
//! ignored tests, the real model.

use std::path::PathBuf;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::model::Model;

#[derive(Deserialize)]
pub(crate) struct Reference {
    pub text: Vec<usize>,
    pub steps: Vec<[f32; 3]>,
    pub out: Vec<Vec<f32>>,
    pub phi: Vec<Vec<f32>>,
    pub log_probs: Vec<Vec<f32>>,
    pub score: f32,
}

pub(crate) fn tiny() -> Model {
    Model::from_bytes(include_bytes!("../tests/fixtures/tiny.fchw")).unwrap()
}

pub(crate) fn tiny_reference() -> Reference {
    serde_json::from_str(include_str!("../tests/fixtures/tiny.json")).unwrap()
}

/// The model `GARGOT_MODEL` names, and its folder.
pub(crate) fn real_model() -> (Model, PathBuf) {
    let path = std::env::var_os("GARGOT_MODEL").map(PathBuf::from);
    let path = path.expect("GARGOT_MODEL names the model file");
    let model = Model::from_bytes(&std::fs::read(&path).unwrap()).unwrap();
    (model, path.parent().unwrap().to_path_buf())
}

/// The tiny model with other letters, 5 of them, and any limit, also one no
/// model file can have: its scores are far above 1.
pub(crate) fn tiny_with(alphabet: &str, pass: f32) -> Model {
    let m = tiny();
    let header = crate::model::Header {
        alphabet: alphabet.into(),
        pass,
        ..m.header().clone()
    };
    Model::assemble(header, |name, _, _| Ok(m.numbers(name))).unwrap()
}

/// The tiny model with numbers in its networks that lead nowhere.
pub(crate) fn senseless() -> Model {
    let bytes = include_bytes!("../tests/fixtures/tiny.fchw");
    let header = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let mut out = bytes[..bytes.len() - 32].to_vec();
    for (i, number) in out[12 + header..].chunks_mut(4).enumerate() {
        let v = if i % 3 == 0 { -3e38_f32 } else { 3e38 };
        number.copy_from_slice(&v.to_le_bytes());
    }
    let sum = Sha256::digest(&out);
    out.extend(sum);
    Model::from_bytes(&out).unwrap()
}
