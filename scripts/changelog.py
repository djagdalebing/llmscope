"""Generate a Markdown changelog from conventional commits.

Reads ``git log`` between the previous tag and HEAD (or an explicit range),
groups commits by conventional-commit type, and prints Markdown suitable for
GitHub release notes.

Usage::

    python scripts/changelog.py                # previous tag .. HEAD
    python scripts/changelog.py --range v0.1.0..HEAD
    python scripts/changelog.py --input log.txt  # newline-separated subjects
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Sequence

SECTION_ORDER = [
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("perf", "Performance"),
    ("refactor", "Refactoring"),
    ("docs", "Documentation"),
    ("test", "Tests"),
    ("build", "Build"),
    ("ci", "CI"),
    ("chore", "Chores"),
]

COMMIT_RE = re.compile(
    r"^(?P<type>[a-z]+)(?:\((?P<scope>[^)]+)\))?(?P<breaking>!)?:\s*(?P<subject>.+)$"
)


def parse_commit(line: str) -> dict[str, str] | None:
    """Parse one conventional-commit subject; None if it doesn't conform."""
    match = COMMIT_RE.match(line.strip())
    if match is None:
        return None
    return {
        "type": match["type"],
        "scope": match["scope"] or "",
        "breaking": "!" if match["breaking"] else "",
        "subject": match["subject"].strip(),
    }


def render(subjects: Sequence[str], version: str = "Unreleased") -> str:
    """Render grouped Markdown from raw commit subject lines."""
    sections: dict[str, list[str]] = {}
    breaking: list[str] = []
    other: list[str] = []
    for line in subjects:
        if not line.strip():
            continue
        parsed = parse_commit(line)
        if parsed is None:
            other.append(line.strip())
            continue
        scope = f"**{parsed['scope']}**: " if parsed["scope"] else ""
        entry = f"- {scope}{parsed['subject']}"
        if parsed["breaking"]:
            breaking.append(entry)
        sections.setdefault(parsed["type"], []).append(entry)

    out = [f"## {version}", ""]
    if breaking:
        out += ["### Breaking Changes", "", *breaking, ""]
    for key, title in SECTION_ORDER:
        if key in sections:
            out += [f"### {title}", "", *sections[key], ""]
    known_types = {key for key, _ in SECTION_ORDER}
    misc = [
        entry
        for commit_type, entries in sorted(sections.items())
        if commit_type not in known_types
        for entry in entries
    ]
    if other:
        misc += [f"- {line}" for line in other]
    if misc:
        out += ["### Other", "", *misc, ""]
    if not breaking and not sections and not other:
        out += ["No changes.", ""]
    return "\n".join(out)


def git_subjects(commit_range: str | None) -> list[str]:
    """Commit subjects for the range (previous tag .. HEAD when omitted)."""
    if commit_range is None:
        tags = subprocess.run(
            ["git", "describe", "--tags", "--abbrev=0", "HEAD^"],
            capture_output=True,
            text=True,
        )
        commit_range = f"{tags.stdout.strip()}..HEAD" if tags.returncode == 0 else "HEAD"
    result = subprocess.run(
        ["git", "log", "--pretty=format:%s", commit_range],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--range", dest="commit_range", default=None, help="git range")
    parser.add_argument("--version", default="Unreleased", help="heading for this release")
    parser.add_argument(
        "--input", default=None, help="read subjects from a file instead of git log"
    )
    args = parser.parse_args(argv)

    if args.input is not None:
        with open(args.input, encoding="utf-8") as fh:
            subjects = fh.read().splitlines()
    else:
        subjects = git_subjects(args.commit_range)
    print(render(subjects, version=args.version))
    return 0


if __name__ == "__main__":
    sys.exit(main())
