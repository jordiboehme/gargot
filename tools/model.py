"""Provides the handwriting models of Gargot. Python 3.9 or newer, no packages.

  python3 -I tools/model.py fetch MODEL.json DIR   downloads the finished model
  python3 -I tools/model.py build MODEL.json DIR   makes it from its source files
  python3 -I tools/model.py check MODEL.json       did the source files change?

MODEL.json is a file in models/. It pins everything: the commit and the sha256
of the source files, and the sha256 of the finished model. `fetch` and `build`
fail when a sum does not match, and keep a file that is already right.

`check` compares the default branch of the source repository with the pins. It
changes nothing. It ends with 0 (same), 1 (changed) or 2 (could not look).

Nothing stored in a source file is ever run: the unpickler knows tensors and
plain values, and refuses everything else.

The .fchw format, all numbers little endian: the four bytes `FCHW`, the format
version (u32), the length of the header (u32), the header as JSON, the numbers
of every tensor row by row (f32 or f16), and the sha256 of all that.
"""

import argparse
import collections
import hashlib
import json
import os
import pathlib
import pickle
import struct
import sys
import tempfile
import urllib.request
import zipfile

FORMAT_VERSION = 1


class _Unpickler(pickle.Unpickler):
    """Reads a checkpoint without running any code from it."""

    def persistent_load(self, pid):
        return pid[2]  # the name of the storage in the archive

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda key, offset, size, stride, *rest: _Tensor(key, offset, size, stride)
        if module == "torch" and name.endswith("Storage"):
            return name
        if module.split(".")[0] == "numpy" or (module, name) == ("_codecs", "encode"):
            return lambda *args, **kwargs: None  # scalars nobody needs
        raise pickle.UnpicklingError(f"not allowed in a checkpoint: {module}.{name}")


class _Tensor:
    def __init__(self, key, offset, size, stride):
        self.key, self.offset, self.size = key, offset, tuple(size)
        expected, step = [], 1
        for n in reversed(self.size):
            expected.insert(0, step)
            step *= n
        if tuple(stride) != tuple(expected):
            raise SystemExit("a tensor is not stored row by row")
        self.count = step


def load(path, sha256):
    """The tensors ({name: (shape, [float])}) and the other values of a checkpoint."""
    with open(path, "rb") as f:
        found = hashlib.sha256(f.read()).hexdigest()
    if found != sha256:
        raise SystemExit(f"{path} is not the expected file (sha256 {found})")
    with zipfile.ZipFile(path) as z:
        root = z.namelist()[0].split("/")[0]
        with z.open(f"{root}/data.pkl") as f:
            data = _Unpickler(f).load()

        def values(t):
            raw = z.read(f"{root}/data/{t.key}")
            return list(struct.unpack_from(f"<{t.count}f", raw, 4 * t.offset))

        tensors = {k: (v.size, values(v)) for k, v in data.pop("model_state").items()}
        rest = {k: values(v) if isinstance(v, _Tensor) else v for k, v in data.items()}
    return tensors, rest


def write(path, header, tensors, dtype="f32"):
    """Writes a .fchw file. `tensors` is {name: (shape, [float])}."""
    code = {"f32": "f", "f16": "e"}[dtype]
    listed, body = [], bytearray()
    for name, (shape, numbers) in tensors.items():
        listed.append({"name": name, "shape": list(shape), "offset": len(body)})
        body += struct.pack(f"<{len(numbers)}{code}", *numbers)
    text = json.dumps({**header, "dtype": dtype, "tensors": listed}).encode()
    out = b"FCHW" + struct.pack("<II", FORMAT_VERSION, len(text)) + text + body
    with open(path, "wb") as f:
        f.write(out + hashlib.sha256(out).digest())


def convert(spec, writer_path, reader_path, out):
    """Turns the two checkpoints of Ductus into one model file."""
    source = spec["source"]
    writer, w = load(writer_path, source["writer"]["sha256"])
    reader, r = load(reader_path, source["reader"]["sha256"])
    for key in ("char_to_idx", "mean", "std"):
        if w[key] != r[key]:
            raise SystemExit(f"the two checkpoints disagree on {key}")
    alphabet = sorted(w["char_to_idx"], key=w["char_to_idx"].get)
    if [w["char_to_idx"][c] for c in alphabet] != list(range(len(alphabet))):
        raise SystemExit("the alphabet has gaps")
    header = {
        "name": spec["header_name"],
        "alphabet": "".join(alphabet),
        "mean": w["mean"],
        "std": w["std"],
        "cap_height": spec["cap_height"],
        "x_height": spec["x_height"],
        "hidden": w["config"]["hidden"],
        "mixtures": w["config"]["mixtures"],
        "attention": w["config"]["attn"],
        "reader_hidden": r["hidden"],
        "reader_layers": r["layers"],
    }
    tensors = {f"writer.{k}": v for k, v in writer.items()}
    tensors.update({f"reader.{k}": v for k, v in reader.items()})
    write(out, header, tensors, spec["dtype"])


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def download(url, path):
    if not url.startswith("https://"):
        raise SystemExit(f"not an https address: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "gargot-model"})
    with urllib.request.urlopen(request, timeout=120) as response, open(path, "wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)


def put(spec, folder, make):
    """Lets `make` write the model under a temporary name, checks it, then renames it."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / spec["file"]
    if out.exists() and sha256_of(out) == spec["sha256"]:
        print(f"{out}: already here")
        return
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        part = pathlib.Path(tmp) / spec["file"]
        make(part)
        found = sha256_of(part)
        if found != spec["sha256"]:
            raise SystemExit(f"{spec['file']} has the wrong sha256: {found}")
        os.replace(part, out)
    print(f"{out}: sha256 {spec['sha256']}")


def fetch(spec, folder):
    put(spec, folder, lambda part: download(spec["url"], part))


def build(spec, folder):
    source = spec["source"]

    def make(part):
        paths = []
        for which in ("writer", "reader"):
            path = part.parent / f"{which}.pth"
            download(
                f"https://raw.githubusercontent.com/{source['repository']}/{source['commit']}/{source[which]['path']}",
                path,
            )
            paths.append(path)
        convert(spec, *paths, part)

    put(spec, folder, make)


def changes(spec, listed):
    """What differs between the pins and `listed`, {path: git blob} of the source repository."""
    source = spec["source"]
    pins = {source[which]["path"]: source[which]["blob"] for which in ("writer", "reader", "license")}
    found = []
    for path, blob in pins.items():
        if path not in listed:
            found.append(f"{path}: gone")
        elif listed[path] != blob:
            found.append(f"{path}: changed (git blob {listed[path]})")
    known = {pathlib.PurePosixPath(p).parent for p in pins if p.endswith(".pth")}
    for path in sorted(set(listed) - set(pins)):
        if path.endswith(".pth") and pathlib.PurePosixPath(path).parent in known:
            found.append(f"{path}: new")
    return found


def check(spec):
    repository = spec["source"]["repository"]
    headers = {"User-Agent": "gargot-model", "Accept": "application/vnd.github+json"}
    if os.environ.get("GH_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GH_TOKEN']}"
    url = f"https://api.github.com/repos/{repository}/git/trees/HEAD?recursive=1"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
            tree = json.load(response)
        if tree["truncated"]:
            raise ValueError("the list of files is not complete")
        listed = {entry["path"]: entry["sha"] for entry in tree["tree"] if entry["type"] == "blob"}
    except (OSError, ValueError, KeyError) as e:
        print(f"could not look at {repository}: {e}", file=sys.stderr)
        return 2
    found = changes(spec, listed)
    print("\n".join(found) or f"{repository}: the same files as in {spec['name']}")
    return 1 if found else 0


def main():
    ap = argparse.ArgumentParser(description="Provides the handwriting models of Gargot.")
    commands = ap.add_subparsers(dest="command", required=True)
    for name, text in (("fetch", "download the finished model"), ("build", "make it from its source files")):
        one = commands.add_parser(name, help=text)
        one.add_argument("model", help="a file in models/")
        one.add_argument("folder")
    commands.add_parser("check", help="did the source files change?").add_argument("model", help="a file in models/")
    a = ap.parse_args()
    with open(a.model, encoding="utf-8") as f:
        spec = json.load(f)
    if a.command == "check":
        return check(spec)
    {"fetch": fetch, "build": build}[a.command](spec, a.folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
