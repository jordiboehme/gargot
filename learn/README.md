# gargot-learn

This crate learns a person's handwriting for [Gargot](https://github.com/jordiboehme/gargot). It takes the pen strokes of written lines and the text of each line. Out comes a model that writes in that hand.

**You have a Supernote?** Then you don't need to write any code. Use [Notedown](https://github.com/jordiboehme/notedown).

This crate is for programmers. It does these things:

- It pairs pen strokes with lines of text (`ink_lines`, `pair`).
- It judges the lines and asks about the ones where the text may be wrong (`look`).
- It gives you sentences to copy, for the letters that are still rare (`practice`).
- It learns the hand (`learn`) and writes with it (`write`).
- It keeps the answers and models in a private folder (`HandFolder`).

It has no network code. Your program downloads the base model (`BASE.url`), chooses its place and gives the bytes to `BASE.open`.

## Use it

```sh
cargo add gargot-learn
```

```rust,no_run
use std::error::Error;
use std::path::Path;

use gargot_learn::{BASE, Control, HandFolder, Line, learn, write};

fn learn_and_write(data: &Path, lines: &[Line]) -> Result<(), Box<dyn Error>> {
    let base = BASE.open(&std::fs::read(BASE.file_name)?)?;

    std::fs::create_dir_all(data)?;
    let folder = HandFolder::at(data, "mine")?;
    folder.claim()?;
    let _lock = folder.lock()?;

    // It takes minutes.
    let answers = folder.answers()?;
    let (model, went) = learn(&base, lines, &answers, 1, &Control::new())?;
    folder.keep_model(&model.to_bytes())?;
    println!("{} of {} test words can be read", went.readable, went.words);

    let line = write(&model, "Hello there", 1)?;
    println!("{} strokes", line.strokes.len());
    Ok(())
}
```

You make a `Line` from its text and its pen strokes:

```rust
use gargot_learn::Line;

let mut line = Line::new("Hello there", vec![vec![[0.0, 0.0], [3.0, 5.0]]]);
// Only when it is from a note.
line.note = "Diary".into();
line.page = 2;
```

The points are x and y, and y goes down. `look` and `learn` take any unit, but all lines of one call must have the same one and about the same size, or small lines can be left out. `ink_lines` and `pair` need the pixels of a Supernote page (1404 x 1872, 300 per inch), so scale other strokes to that first.

`look` gives you the lines to ask the person about. Keep each correction with `folder.answer(&line.id, Some(Answer::Text(text)))`, or `Answer::LeaveOut` for a line to skip. The next `look` and `learn` get them from `folder.answers()`. A line that is nearly one of the practice sentences gets the exact sentence and counts as checked, so nobody has to confirm it.

`learn` needs at least 50 good lines (`ENOUGH`). More is better.

Without the default feature `learn` you get the lines, the answers and the private folder, but not Gargot.

## Keep it private

A learned model can imitate the handwriting of a person. Only learn a hand when that person agrees. Treat the model like a signature.

Texts and strokes never get into an error or a `Debug` output of this crate, with two exceptions:

- The error for a typed text that cannot be written names the characters that are not possible.
- `WrittenLine` comes from Gargot and shows its strokes with `{:?}`. Do not log it.

A `Look` shows with `{:?}` which letters are still rare, but no text and no strokes.

## May I use the model?

The code of this crate is under the MPL-2.0. The base model has different terms. It comes from [Ductus](https://github.com/milar111/Ductus), which is under the MIT license. It learned from the IAM database, which is free for non-commercial research. The Ductus README says that the model follows the same terms.

A model that you learn starts from the base model, so treat it the same way. The [README of Gargot](https://github.com/jordiboehme/gargot#may-i-use-the-model) says more.

## The private folder

The files are in `<data>/hand/<name>/`. On Mac and Linux only you can open them. On Windows they have the rights of `<data>`, so choose a data folder that only this person can open. The data folder `<data>` must exist, `HandFolder` never makes it.

- Keep one `HandFolder` open for each hand. Clones are fine.
- After a `delete` this folder writes nothing any more. Open a new one.
- When another program deleted the folder and somebody made it again, a `HandFolder` from before gives `Gone`. It never reads, changes or deletes the new one. This works from its first `claim` or write on.
- Call `sweep(data)` when your program starts. It finishes a delete that a crash cut off.
- On Windows a delete can fail with `Busy` while a file of the folder is open. Nothing was changed then. Close it and try again.
