The first handwriting model for Gargot: a small neural network that writes a line of text as pen strokes.

This is a data file, not a program. An app that uses Gargot downloads it for you.

## Where it comes from

- **The model:** it is the base model of [Ductus](https://github.com/milar111/Ductus) by Daniel Yordanov. Thank you, Daniel!
- **The original files:** `checkpoints/pretrained_model.pth` (it writes) and `checkpoints/recognizer.pth` (it reads the result back), from commit [47efe98](https://github.com/milar111/Ductus/tree/47efe98c0c33cf5840c9ea4b4e1d5ed9da7e1e74/checkpoints).
- **What I changed:** both are in one file now, in Gargot's own format and with half the precision to save space. I didn't train anything.
- **The training data:** Daniel trained the model on the [IAM On-Line Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database). Thank you to the researchers who made it!

## License

- Ductus is under the MIT license, Copyright (c) 2026 Daniel Yordanov. The full text is in `LICENSE-Ductus.txt`.
- The training data is free for non-commercial research. The Ductus README says that the model follows the same terms. Please keep that in mind before you use it.
- The model is not under Gargot's own license (MPL-2.0).

Daniel and the IAM researchers are not part of Gargot and don't endorse it.

## Check it

`SHA256SUMS` has the checksums. GitHub built the file from the originals, and you can do the same:

```sh
python3 -I tools/model.py build models/ductus-base-1.json out
```
