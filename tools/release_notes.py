#!/usr/bin/env python3
"""Checks the release notes of the versions in the two Cargo.toml.

usage: release_notes.py [tag]

Without a tag both crates are checked, with a tag only its crate.
The rules are in CONTRIBUTING.md, part "Release".
"""

import pathlib
import re
import sys

# The crate, its Cargo.toml and what its tags and notes have before the version.
CRATES = [
    ("gargot", "Cargo.toml", "v"),
    ("gargot-learn", "learn/Cargo.toml", "learn-v"),
]


def version(manifest):
    """The version of the package, not one of a dependency."""
    package = manifest.read_text(encoding="utf-8").split("[package]", 1)[1].split("\n[", 1)[0]
    return re.search(r'^version = "([^"]+)"', package, re.MULTILINE).group(1)


def problems(text):
    found = []
    lines = text.splitlines()
    sections, intro, name = {}, [], None
    for line in lines[1:]:
        if line.startswith("## "):
            name = line[3:].strip()
            sections[name] = []
        elif line.strip():
            (intro if name is None else sections[name]).append(line)

    motto = lines[0][2:].strip() if lines and lines[0].startswith("# ") else ""
    if not motto:
        found.append("the first line is the motto: # Mischief Managed")
    elif re.search(r"\d+\.\d+\.\d+", motto):
        found.append("the first line is the motto, the version is already the name of the release")
    if not intro:
        found.append("one line under the motto says what the release is about")
    if not {"New & Noteworthy", "Fixes"} & sections.keys():
        found.append('a section "New & Noteworthy" or "Fixes" is missing')
    if "Breaking changes" not in sections:
        found.append('the section "Breaking changes" is missing, write "None." when there are none')
    for name, body in sections.items():
        if not body:
            found.append(f'the section "{name}" says nothing')
    if re.search("[\u2013\u2014]", text):
        found.append('use a plain hyphen "-", no long dash')
    return found


def check(root, tag=None):
    crates = CRATES
    if tag is not None:
        crates = [crate for crate in CRATES if tag.startswith(crate[2])]
        if not crates:
            return [f"no crate has a tag like {tag!r}"]

    found = []
    for name, manifest, prefix in crates:
        current = prefix + version(root / manifest)
        if tag not in (None, current):
            found.append(f"the tag {tag} is not the version of {name}, that is {current}")
            continue
        file = f"release-notes/{current}.md"
        path = root / file
        if not path.is_file():
            found.append(f"{file} is missing")
            continue
        found += [f"{file}: {problem}" for problem in problems(path.read_text(encoding="utf-8"))]
    return found


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: release_notes.py [tag]")
    found = check(pathlib.Path(__file__).parent.parent, *sys.argv[1:])
    for problem in found:
        print(problem, file=sys.stderr)
    sys.exit(1 if found else 0)
