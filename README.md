<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jordiboehme/gargot/main/assets/banner-dark.svg">
    <img src="https://raw.githubusercontent.com/jordiboehme/gargot/main/assets/banner-light.svg" width="720" alt="The word Gargot in handwriting, and below it, smaller: Your words, my scribble. A pen draws it stroke by stroke">
  </picture>
</p>

<h1 align="center">Gargot</h1>

<p align="center">
  <strong>Your words, my scribble.</strong><br>
  Type a line and get it back as handwriting: real pen strokes, not a font and not a picture.<br>
  A small neural network in plain Rust that runs on your own computer.
</p>

<p align="center">
  <a href="#status">Status</a> ·
  <a href="#what-it-does">Features</a> ·
  <a href="#use-it">Use it</a> ·
  <a href="#teach-it-your-hand">Your hand</a> ·
  <a href="#made-for">Made for</a> ·
  <a href="#built-on-ductus">Built on Ductus</a> ·
  <a href="#the-model">The model</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="#sponsors">Sponsor</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/jordiboehme/gargot" alt="License: MPL-2.0"></a>
  <a href="#status"><img src="https://img.shields.io/badge/status-early-orange" alt="Status: early"></a>
  <a href="https://github.com/jordiboehme/crystalline"><img src="https://raw.githubusercontent.com/jordiboehme/gargot/main/.github/badges/works-best-with-crystalline.svg" alt="Works best with Crystalline"></a>
  <a href="https://ko-fi.com/V7V31T6CL9"><img src="https://img.shields.io/badge/Ko--fi-support-FF5E5B?logo=kofi&logoColor=white" alt="Support on Ko-fi"></a>
</p>

*Gargot* is Catalan for a scribble: messy handwriting, or lines somebody draws without much care. You say it "gər-GOT".

A handwriting font repeats itself. Every "e" is the same "e", and on a card people notice. Gargot writes each letter new, so no two are quite the same. The words at the top of this page were written by Gargot itself.

It gives you the path of the pen, so a pen plotter can write it with a real pen.

## Status

Early, but it writes. The crate is young, so the API can still change between 0.x versions.

## What it does

- **Text in, strokes out.** You get a list of pen strokes with their points, in the order a hand would write them.
- **Umlauts, accents and signs.** The network only learned English. Gargot adds the marks for German, Spanish, Catalan (yes, "col·lecció" works), French, Polish, Czech and more. It also draws the signs the network can't write.
- **It reads its own writing.** A second network reads every try, and the best one wins. If a line is still hard to read, Gargot tells you.
- **It can learn your hand.** Give it lines you wrote with a digital pen and the text of each line. [See below](#teach-it-your-hand).
- **From wild to neat.** You choose how careful the hand is.
- **Everything local.** No account, no cloud. Plain Rust on the CPU, no Python and no GPU. A line takes about half a second on my Mac (an M5).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jordiboehme/gargot/main/assets/accents-dark.svg">
    <img src="https://raw.githubusercontent.com/jordiboehme/gargot/main/assets/accents-light.svg" width="640" alt="Three handwritten lines: Grüße aus Köln, ça va? - ¡Mañana será otro día! - Un gargot fet amb cura">
  </picture>
</p>

It has limits. Greek, Cyrillic, Arabic, Hebrew and other scripts don't work. The network finds some languages harder than others: Polish and Croatian need more tries than German or Spanish.

## Use it

Gargot is a Rust library. It needs Rust 1.99 or newer and the [model](#the-model).

```sh
cargo add gargot
```

```rust
use gargot::{Control, Model, Options};

let model = Model::from_bytes(&std::fs::read("ductus-base-1.fchw")?)?;
let options = Options::default().neatness(0.7).seed(7);
let line = model.write("Grüße aus Köln", &options, &Control::new())?;

for stroke in &line.strokes {
    // Points as [x, y]. A capital letter is 1.0 high, the letters stand on y = 0.
}
```

Good to know:

- **Another seed, another try.** Keep the strokes, not the seed: another computer may round differently.
- **It takes time.** A long line on one core can need several seconds. Call it on a thread of its own. `Control` tells how far it is, and stops it.
- **On a small server** use `Options::threads(1)`, so the rest keeps running.

Just want to see it write? This makes an SVG:

```sh
cargo run --release --example write -- out/ductus-base-1.fchw hello.svg "Hello there"
```

## Teach it your hand

Gargot can learn how you write. It needs lines you wrote with a digital pen (a Supernote, a drawing tablet, anything that records the path of the pen) and the text of every line. No GPU, no Python, no cloud: your notes never leave your computer. Gargot doesn't open the files of your device, so getting the strokes out of them is up to your program.

**You have a Supernote?** Then you don't need to write any code. [Notedown](https://github.com/jordiboehme/notedown) for the Mac (0.3.0 or newer) learns your hand from the notes you have already. It finds the lines, reads their text and asks you where it isn't sure: open Settings, Handwriting. When it's done, you can export the model and use it with Gargot.

For everything else there is the library:

```sh
cargo add gargot --features train
```

```rust
use gargot::train::{LearnOptions, Sample};
use gargot::{Control, Model};

let base = Model::from_bytes(&std::fs::read("ductus-base-1.fchw")?)?;
let samples: Vec<Sample> = my_lines(); // the text and the strokes of each line
let learned = base.learn("my hand", &samples, &LearnOptions::default(), &Control::new())?;
std::fs::write("my-hand.fchw", learned.model.to_bytes())?;
```

The crate [`gargot-learn`](learn/) does the work around this for you. It takes your pen strokes and texts, asks about doubtful lines, gives you sentences to copy and keeps the model in a private folder.

Good to know:

- **How many lines:** at least 50 good ones. More is better. I used 1000 lines from my notes, and 564 of them were good enough to learn from.
- **Wrong texts are no problem.** Gargot reads every line itself. It leaves out the ones where the text doesn't fit, and tells you which ones it isn't sure about. So the text can come from a handwriting recognition.
- **About the same size.** A few large headings are fine. When many lines are much larger than the others, scale them down first.
- **No notes at hand?** `train::practice` gives you sentences to copy. They have the letters that are still rare in your lines.
- **It takes time.** 1000 lines took 10 minutes on my Mac (an M5) and 1.4 GB of memory. A small Linux server with 4 cores needed 20 minutes for 120 lines. An old computer can need hours.
- **It gets as close to your hand as it can, but you can still read it.** After every round it writes test words. When it can read less than half of them, it stops. If your handwriting is terrible (mine is), the result is a bit tidier than you.
- **Umlauts and accents** are not learned yet: lines with them are left out. The new model can still write them, because Gargot adds the marks itself.

There is an example that does all of this with a JSON file:

```sh
cargo run --release --features train --example learn -- out/ductus-base-1.fchw my-lines.json my-hand.fchw
```

Two things to keep in mind:

- **A learned model can imitate a person's handwriting.** Only teach it a hand when that person agrees, and treat the file like a signature: keep it private.
- **The terms of the base model stay.** A model that learned from `ductus-base-1` has [the same terms](#may-i-use-the-model).

## Made for

I write Gargot for two apps of mine. Both are free and open source:

- **[FlatCraft](https://flatcraft.diy)** is for your cutting plotter: vinyl, paper, and pens too. It keeps good machines out of landfill, with pro results and a journal that remembers every cut. It writes your cards and gift tags by hand.
- **[Notedown](https://github.com/jordiboehme/notedown)** reads the handwriting on your Supernote and turns it into Markdown for you and your AI agents. It can also [learn your hand](#teach-it-your-hand) from your notes. The next idea is the way back: text that lands in your notes as ink. That one is not built yet.

You use Gargot, too? Tell me in an [issue](https://github.com/jordiboehme/gargot/issues), and I'll add your project here.

## Built on Ductus

Gargot would not exist without [**Ductus**](https://github.com/milar111/Ductus) by **Daniel Yordanov**. Ductus learns your handwriting and lets a pen plotter write with it. Daniel trained the network that writes and the one that reads it back. The trick to let the second one judge the first comes from Ductus, too. He put it all on GitHub for everybody and kindly let me use his models. Thank you, Daniel!

Gargot can [learn your hand](#teach-it-your-hand) itself now, and that stands on Daniel's work, too: the settings of the training and the idea to reward writing that can be read come from Ductus. Ductus also has a recorder for your lines. A model you made there works in Gargot (`Model::with_writer`).

Two more thanks:

- **Alex Graves** for the idea behind the network: [Generating Sequences With Recurrent Neural Networks](https://arxiv.org/abs/1308.0850) (2013).
- **The researchers of the [IAM On-Line Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database)** and everybody who wrote for it. The model learned from their lines.

The Rust code is new. It was written from the paper and from the names and sizes in the model files, not from the Ductus source.

None of these people are part of Gargot or endorse it. If something is wrong here, it's my fault.

## The model

The model is a file of about 15 MB. It is not in git. Every model has its own [release](https://github.com/jordiboehme/gargot/releases), and the file of a release never changes. A new model gets a new release.

Get it (Python 3.9 or newer, no packages):

```sh
git clone https://github.com/jordiboehme/gargot
cd gargot
python3 -I tools/model.py fetch models/ductus-base-1.json out
```

It downloads the file and checks its SHA-256. A wrong file never ends up in the folder. For your own build you can also take the address and the checksum from [`models/ductus-base-1.json`](models/ductus-base-1.json).

You don't have to trust my file. This makes it from the original Ductus files and gives the same bytes:

```sh
python3 -I tools/model.py build models/ductus-base-1.json out
```

Once a week a job looks if the files in the Ductus repository changed, and opens an issue if they did. A new model never comes in by itself: I look at its handwriting first.

### May I use the model?

Please read this before you build something with it. The code here and the model have different terms:

- **The code** is under the [MPL-2.0](LICENSE).
- **The model** comes from Ductus, which is under the [MIT license](models/LICENSE-Ductus.txt). It learned from the IAM database, which is free for non-commercial research. The Ductus README says that the model follows the same terms.

## Something wrong?

[Open an issue](https://github.com/jordiboehme/gargot/issues). For a security problem, read [SECURITY.md](SECURITY.md).

## Sponsors

Gargot is free and open source. If it wrote your cards for you, you can support the work here:

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/V7V31T6CL9)
[![PayPal](https://img.shields.io/badge/PayPal-sponsor-blue?logo=paypal)](https://paypal.me/jordiboehmelopez)

And give [Ductus](https://github.com/milar111/Ductus) a star.

## License

[MPL-2.0](https://www.mozilla.org/en-US/MPL/2.0/) for the code. The model has [its own terms](#may-i-use-the-model).
