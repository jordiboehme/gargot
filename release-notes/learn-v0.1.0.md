# The Wand Chooses the Wizard

The part that learns a hand is a library of its own now: gargot-learn.

## New & Noteworthy

- **Your program can learn a handwriting.** Give it the pen strokes of written lines and their text. It checks which lines are good, asks about the ones where the text may be wrong and learns a model that writes like that person. 50 good lines are enough to start.
- **It knows which letters are rare** in the lines, and gives you sentences with those letters to copy.
- **The model stays private.** Answers and models are in a folder of their own. On Mac and Linux only the person can open it, on Windows it has the rights of the folder around it. A delete really removes them. If a crash cuts it off, `sweep` finishes it at the next start.
- **It runs on Windows, Linux and Mac.** I tested it on Windows only with automatic tests. If something is wrong there, please open an issue.
- **It has no network code.** Your program downloads the base model, the library checks it.

This is the code that learns your hand in [Notedown](https://github.com/jordiboehme/notedown) 0.3.0. You have a Supernote? Then use Notedown, you don't need to write any code.

The base model comes from Ductus and learned from the IAM database, which is free for non-commercial research. A model that you learn starts from it, so the same terms apply.

## Breaking changes

None. This is the first version.
