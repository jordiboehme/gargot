"""python3 -m unittest discover -s tests"""

import copy
import hashlib
import importlib.util
import json
import pathlib
import pickle
import struct
import tempfile
import unittest
import zipfile
from unittest import mock

HERE = pathlib.Path(__file__).parent
FIXTURES = HERE / "fixtures"  # two tiny checkpoints with random numbers, they hold nothing of Ductus

_spec = importlib.util.spec_from_file_location("model", HERE.parent / "tools" / "model.py")
model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model)


def tiny():
    pins = {
        which: {"path": f"checkpoints/{which}.pth", "sha256": model.sha256_of(FIXTURES / f"{which}.pth"), "blob": which}
        for which in ("writer", "reader")
    }
    return {
        "name": "tiny-1", "file": "tiny-1.fchw", "sha256": "", "url": "https://example.org/tiny-1.fchw",
        "header_name": "tiny", "dtype": "f16", "cap_height": 2.0, "x_height": 1.0,
        "source": {**pins, "license": {"path": "LICENSE", "blob": "license"}},
    }


class Convert(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)

    def make(self, spec, out):
        read = model.load

        def with_config(path, sha256):  # the tiny writer was saved without it
            tensors, rest = read(path, sha256)
            return tensors, {"config": {"hidden": 8, "mixtures": 2, "attn": 2}, **rest}

        with mock.patch.object(model, "load", with_config):
            model.convert(spec, FIXTURES / "writer.pth", FIXTURES / "reader.pth", out)

    def test_the_file_is_what_the_format_says(self):
        out = self.folder / "tiny.fchw"
        self.make(tiny(), out)
        raw = out.read_bytes()
        self.assertEqual(raw[:4], b"FCHW")
        version, length = struct.unpack("<II", raw[4:12])
        self.assertEqual(version, 1)
        header = json.loads(raw[12 : 12 + length])
        self.assertEqual((header["name"], header["dtype"], header["cap_height"]), ("tiny", "f16", 2.0))
        numbers = 0
        for t in header["tensors"]:
            self.assertEqual(t["offset"], 2 * numbers)
            count = 1
            for n in t["shape"]:
                count *= n
            numbers += count
        self.assertEqual(len(raw), 12 + length + 2 * numbers + 32)
        self.assertEqual(raw[-32:], hashlib.sha256(raw[:-32]).digest())

    def test_the_same_files_give_the_same_bytes(self):
        self.make(tiny(), self.folder / "a")
        self.make(tiny(), self.folder / "b")
        self.assertEqual((self.folder / "a").read_bytes(), (self.folder / "b").read_bytes())

    def test_another_source_file_is_refused(self):
        spec = tiny()
        spec["source"]["writer"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(SystemExit, "not the expected file"):
            self.make(spec, self.folder / "out")

    def test_code_in_a_checkpoint_is_refused_and_not_run(self):
        ran = self.folder / "ran"

        class Bad:
            def __reduce__(self):
                return (pathlib.Path.touch, (ran,))

        bad = self.folder / "bad.pth"
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("bad/data.pkl", pickle.dumps(Bad()))
        with self.assertRaises(pickle.UnpicklingError):
            model.load(bad, model.sha256_of(bad))
        self.assertFalse(ran.exists())


class Put(unittest.TestCase):
    setUp = Convert.setUp

    def test_a_right_file_is_kept_and_a_wrong_one_never_arrives(self):
        spec = tiny()
        spec["sha256"] = hashlib.sha256(b"right").hexdigest()
        out = self.folder / spec["file"]
        with self.assertRaisesRegex(SystemExit, "wrong sha256"):
            model.put(spec, self.folder, lambda part: part.write_bytes(b"wrong"))
        self.assertEqual(list(self.folder.iterdir()), [])
        out.write_bytes(b"old")
        model.put(spec, self.folder, lambda part: part.write_bytes(b"right"))
        self.assertEqual(out.read_bytes(), b"right")
        model.put(spec, self.folder, lambda part: self.fail("it was already here"))

    def test_only_https(self):
        with self.assertRaisesRegex(SystemExit, "not an https address"):
            model.download("http://example.org/model", self.folder / "out")


class Changes(unittest.TestCase):
    same = {"checkpoints/writer.pth": "writer", "checkpoints/reader.pth": "reader", "LICENSE": "license", "README.md": "x"}

    def test_the_same_files_are_no_change(self):
        self.assertEqual(model.changes(tiny(), self.same), [])

    def test_changed_gone_and_new_files_are_named(self):
        listed = copy.copy(self.same)
        listed["checkpoints/writer.pth"] = "other"
        del listed["LICENSE"]
        listed["checkpoints/better.pth"] = "better"
        self.assertEqual(
            model.changes(tiny(), listed),
            ["checkpoints/writer.pth: changed (git blob other)", "LICENSE: gone", "checkpoints/better.pth: new"],
        )


class Models(unittest.TestCase):
    def test_every_model_has_its_pins_notes_and_address(self):
        found = sorted((HERE.parent / "models").glob("*.json"))
        self.assertTrue(found)
        for path in found:
            spec = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(spec["name"], path.stem)
            self.assertEqual(
                spec["url"],
                f"https://github.com/jordiboehme/gargot/releases/download/model-{path.stem}/{spec['file']}",
            )
            self.assertTrue(path.with_suffix(".md").exists())
            for sum_ in (spec["sha256"], spec["source"]["writer"]["sha256"], spec["source"]["reader"]["sha256"]):
                self.assertRegex(sum_, "^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
