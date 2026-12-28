# Contributing to Gargot

Thanks for helping! Samples in your language help as much as code: tell me which words look wrong.

## Test

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo clippy -p gargot-learn --all-targets --no-default-features -- -D warnings
cargo test
cargo test -p gargot-learn
cargo test -p gargot-learn --no-default-features
cargo deny --workspace --all-features check
python3 -m unittest discover -s tests
```

`learn/` holds a second crate, `gargot-learn`. A plain `cargo test` only tests `gargot`, so name the other one.

Some tests need the real model. Download it first, then:

```sh
GARGOT_MODEL="$PWD/out/ductus-base-1.fchw" cargo test --release -- --ignored
```

Two of them compare with the numbers before rounding and fail with the released model. They need a model file with `"dtype": "f32"`, the two Ductus files and `reference.bin` from `tools/reference.py real` in one folder.

The tools in `tools/` use only the Python standard library. Please keep it that way.

After a change to the writing, make a sample sheet before and after with the same seed and look at both:

```sh
cargo run --release --features tools --example sheet -- sheet out/ductus-base-1.fchw out/sheet.svg 11
```

The training needs the feature `train`. After a change there, let it learn a made-up hand (this takes some minutes) and compare the numbers it prints with the ones before:

```sh
GARGOT_MODEL="$PWD/out/ductus-base-1.fchw" cargo test --release --features train it_learns_another_hand -- --ignored --nocapture
```

Its gradients are checked against PyTorch. `tools/reference.py train` makes the numbers for that. Please never put real handwriting of a person into a test or an issue.

## Clean room

The network code is written from [the paper by Alex Graves](https://arxiv.org/abs/1308.0850) and from the names and sizes in the model files. Please don't copy or translate code from other projects. Dependencies must have a permissive or MPL license, and their version should be as low as it works, because apps pin their own.

## Unsafe code

The multiplications in `src/kernel.rs` use the vector instructions of the processor, and that needs `unsafe`. It is the only file where it is allowed. Every `unsafe` block says why it is safe, and there is always a way in plain Rust for processors without these instructions.

## Add a model

1. Write `models/<name>.json`. It pins the commit and the checksums of the source files, and the checksum of the finished model.
2. Write `models/<name>.md`. It becomes the text of the release: where the model comes from, who made it, what it learned from and its license.
3. Open a pull request with a sample of the handwriting.
4. After the merge the maintainer starts the "Model" workflow with that name. It builds the file from its sources and publishes the release only when the checksum is right.

A released model is never changed. A better one gets a new name.

Please only suggest a model when its author allows it.

## Release

There are two crates with their own versions. The tag says which one is released:

| Crate | Version in | Tag | Notes |
| --- | --- | --- | --- |
| `gargot` | `Cargo.toml` | `v<version>` | `release-notes/v<version>.md` |
| `gargot-learn` | `learn/Cargo.toml` | `learn-v<version>` | `release-notes/learn-v<version>.md` |

The notes are written in the pull request that raises the version, and they become the text of the release on GitHub. `python3 tools/release_notes.py` checks them. Without them nothing is published.

- The first line is a motto: `# Mischief Managed`. It names what the release is about. Mottos come from fantasy and adventure, from the stories where writing is magic: maps, diaries, spells and old doors. The name of the release stays the tag.
- One line under it says what the release is about.
- Then the sections "New & Noteworthy", "Fixes" and "Breaking changes". One of the first two can be left out. "Breaking changes" is always there, and says "None." when there are none.
- Write what changes for somebody who uses the crate, not what changed in the code. For a fix, name what they could see.
- Say it when the same text and seed give other strokes than before. It is not a breaking change, but people notice it.
- Short sentences and plain words. The motto is the joke, the rest is useful.

After the merge the maintainer pushes the tag. The "Release" workflow publishes the crate and makes the release. A version that is on crates.io already is not published again, only the release is made. So the first version of a new crate is published by hand, and then tagged.

When `gargot-learn` needs a new `gargot`, release `gargot` first and wait until it is on crates.io.

## Commits

Plain conventional commits (`feat:`, `fix:`, `docs:` and so on). Keep a pull request to one topic.
