# Security policy

## Report a vulnerability

Please don't open a public issue for a security problem. Use GitHub's private vulnerability reporting instead:

1. Open the [Security tab](https://github.com/jordiboehme/gargot/security) of this repository.
2. Click "Report a vulnerability".
3. Describe the problem and how to reproduce it. A sample file helps a lot.

Only the maintainer can see your report.

## How Gargot treats files

- A model from Ductus is a Python pickle, and a pickle can hold code. Gargot never runs it. It reads tensors and plain values and refuses everything else.
- Every download is checked against a SHA-256 in this repository.
- The file of a release never changes.

A way around one of these rules is a security problem. Please report it as described above.
