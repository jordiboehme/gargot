//! The base model: the hand that every own hand starts from.

use gargot::Model;
use sha2::{Digest, Sha256};

use crate::Error;
use crate::line::hex;

/// A model file that is known by its size and SHA-256. This crate does not download it and
/// does not choose its place: the program does, and gives the bytes to [`Base::open`].
#[derive(Debug, Clone, Copy)]
pub struct Base {
    /// The name of the file.
    pub file_name: &'static str,
    /// Its size in bytes.
    pub size: u64,
    /// Its SHA-256 in lowercase hex.
    pub sha256: &'static str,
    /// Where to download it.
    pub url: &'static str,
}

/// The base model of Gargot. It has other terms than the code: it comes from Ductus, which is
/// under the MIT license, and it learned from the IAM database, which is free for
/// non-commercial research. The Ductus README says that the model follows the same terms. A
/// model that you learn starts from it, so treat it the same way.
pub const BASE: Base = Base {
    file_name: "ductus-base-1.fchw",
    size: 14_739_181,
    sha256: "8809b1fd281e7d27ce2fc771a75adbcb2a80c820534e70a6ad7c8cc655a4ffb7",
    url: "https://github.com/jordiboehme/gargot/releases/download/model-ductus-base-1/ductus-base-1.fchw",
};

impl Base {
    /// The model in `bytes`. Its size, its SHA-256 and its content are checked, so call this
    /// each time the file is read. Else [`Error::BaseDamaged`].
    pub fn open(&self, bytes: &[u8]) -> Result<Model, Error> {
        let right = bytes.len() as u64 == self.size && hex(&Sha256::digest(bytes)) == self.sha256;
        if !right {
            return Err(Error::BaseDamaged);
        }
        Model::from_bytes(bytes).map_err(|_| Error::BaseDamaged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learn::tests::TINY;

    const TINY_FILE: Base = Base {
        file_name: "tiny.fchw",
        size: TINY.len() as u64,
        sha256: "af20b85c41781be331db74e57a3eaf17d53a0d586ad535554c8bdfd08493413f",
        url: "",
    };

    #[test]
    fn only_the_right_file_is_loaded() {
        assert_eq!(TINY_FILE.open(TINY).unwrap().name(), "tiny");

        let mut changed = TINY.to_vec();
        changed[TINY.len() / 2] ^= 1;
        for wrong in [&TINY[1..], &changed, b""] {
            let e = TINY_FILE.open(wrong).unwrap_err();
            assert!(matches!(e, Error::BaseDamaged));
            assert_eq!(
                e.to_string(),
                "The base model is damaged. Download it again."
            );
        }
        // A good model, but not the pinned one.
        assert!(matches!(BASE.open(TINY), Err(Error::BaseDamaged)));
        // The pinned bytes, but no model.
        let no_model = Base {
            size: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ..TINY_FILE
        };
        assert!(matches!(no_model.open(b"abc"), Err(Error::BaseDamaged)));
    }
}
