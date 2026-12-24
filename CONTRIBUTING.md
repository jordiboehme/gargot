# Contributing to Gargot

Thanks for helping! The engine is not here yet (see [Status](README.md#status)), so today this is about the model and its tools.

## Test

```sh
python3 -m unittest discover -s tests
```

The tools use only the Python standard library. Please keep it that way.

## Add a model

1. Write `models/<name>.json`. It pins the commit and the checksums of the source files, and the checksum of the finished model.
2. Write `models/<name>.md`. It becomes the text of the release: where the model comes from, who made it, what it learned from and its license.
3. Open a pull request with a sample of the handwriting.
4. After the merge the maintainer starts the "Model" workflow with that name. It builds the file from its sources and publishes the release only when the checksum is right.

A released model is never changed. A better one gets a new name.

Please only suggest a model when its author allows it.

## Commits

Plain conventional commits (`feat:`, `fix:`, `docs:` and so on). Keep a pull request to one topic.
