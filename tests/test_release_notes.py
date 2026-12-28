"""python3 -m unittest discover -s tests"""

import importlib.util
import pathlib
import tempfile
import unittest

HERE = pathlib.Path(__file__).parent

_spec = importlib.util.spec_from_file_location("release_notes", HERE.parent / "tools" / "release_notes.py")
release_notes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release_notes)

GOOD = """# Mischief Managed

A small release.

## Fixes

- **Words:** they stay on the line.

## Breaking changes

None.
"""


class Problems(unittest.TestCase):
    def test_good_notes_have_none(self):
        self.assertEqual(release_notes.problems(GOOD), [])

    def test_windows_line_ends_are_fine(self):
        self.assertEqual(release_notes.problems(GOOD.replace("\n", "\r\n")), [])

    def test_each_rule(self):
        broken = {
            "motto": GOOD.replace("# Mischief Managed\n", ""),
            "name of the release": GOOD.replace("Mischief Managed", "v0.1.1"),
            "one line": GOOD.replace("A small release.\n\n", ""),
            "New & Noteworthy": GOOD.replace("## Fixes", "## Changes"),
            "Breaking changes": GOOD.replace("## Breaking changes\n\nNone.\n", ""),
            "says nothing": GOOD.replace("None.\n", ""),
            "hyphen": GOOD.replace("Words:", "Words \u2014"),
        }
        for says, text in broken.items():
            with self.subTest(says):
                found = release_notes.problems(text)
                self.assertEqual(len(found), 1, found)
                self.assertIn(says, found[0])


class Check(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        (self.root / "release-notes").mkdir()
        (self.root / "learn").mkdir()
        (self.root / "Cargo.toml").write_text(
            '[package]\nname = "gargot"\nversion = "0.2.0"\n\n[dependencies]\nzip = { version = "9.6" }\n',
            encoding="utf-8",
        )
        (self.root / "learn" / "Cargo.toml").write_text(
            '[package]\nname = "gargot-learn"\nversion = "0.1.0"\n\n[dependencies]\ngargot = { version = "0.2" }\n',
            encoding="utf-8",
        )

    def notes(self, name, text=GOOD):
        (self.root / "release-notes" / name).write_text(text, encoding="utf-8")

    def test_the_version_comes_from_the_package(self):
        self.assertEqual(release_notes.version(self.root / "Cargo.toml"), "0.2.0")
        self.assertEqual(release_notes.version(self.root / "learn" / "Cargo.toml"), "0.1.0")

    def test_missing_files_are_named(self):
        found = release_notes.check(self.root)
        self.assertEqual(len(found), 2, found)
        self.assertIn("release-notes/v0.2.0.md", found[0])
        self.assertIn("release-notes/learn-v0.1.0.md", found[1])

    def test_a_missing_file_of_the_second_crate_is_named(self):
        self.notes("v0.2.0.md")
        found = release_notes.check(self.root)
        self.assertEqual(found, ["release-notes/learn-v0.1.0.md is missing"])

    def test_the_files_of_both_crates_are_read(self):
        self.notes("v0.2.0.md")
        self.notes("learn-v0.1.0.md", GOOD.replace("Words:", "Words \u2014"))
        found = release_notes.check(self.root)
        self.assertEqual(len(found), 1, found)
        self.assertIn("release-notes/learn-v0.1.0.md: ", found[0])
        self.notes("learn-v0.1.0.md")
        self.assertEqual(release_notes.check(self.root), [])

    def test_a_tag_checks_only_its_crate(self):
        self.notes("learn-v0.1.0.md")
        self.assertEqual(release_notes.check(self.root, "learn-v0.1.0"), [])
        self.assertEqual(release_notes.check(self.root, "v0.2.0"), ["release-notes/v0.2.0.md is missing"])

    def test_a_tag_without_learn_is_not_gargot_learn(self):
        self.notes("v0.2.0.md")
        self.notes("learn-v0.1.0.md")
        found = release_notes.check(self.root, "v0.1.0")
        self.assertEqual(found, ["the tag v0.1.0 is not the version of gargot, that is v0.2.0"])

    def test_an_unknown_tag_is_named(self):
        for tag in ["ductus-base-1", "learn-0.1.0", ""]:
            with self.subTest(tag):
                found = release_notes.check(self.root, tag)
                self.assertEqual(len(found), 1, found)
                self.assertIn("no crate", found[0])


if __name__ == "__main__":
    unittest.main()
