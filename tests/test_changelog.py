"""The release changelog generator (scripts/changelog.py)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from changelog import git_subjects, main, parse_commit, render

SCRIPT = Path(__file__).parent.parent / "scripts" / "changelog.py"


def test_parse_conventional_commits() -> None:
    assert parse_commit("feat(sdk): add redaction hook") == {
        "type": "feat",
        "scope": "sdk",
        "breaking": "",
        "subject": "add redaction hook",
    }
    assert parse_commit("fix: handle empty windows") == {
        "type": "fix",
        "scope": "",
        "breaking": "",
        "subject": "handle empty windows",
    }
    parsed = parse_commit("feat(api)!: drop v0 ingest route")
    assert parsed is not None and parsed["breaking"] == "!"
    assert parse_commit("updated some stuff") is None
    assert parse_commit("Merge branch 'main'") is None


def test_render_groups_and_orders_sections() -> None:
    out = render(
        [
            "fix(collector): reject end_time before start_time",
            "feat(alerts): webhook notifier",
            "feat(sdk)!: rename observe() kind argument",
            "docs: explain PSI math",
            "random non-conforming commit",
        ],
        version="v0.2.0",
    )
    assert out.startswith("## v0.2.0")
    assert "### Breaking Changes" in out
    assert "- **sdk**: rename observe() kind argument" in out
    assert out.index("### Features") < out.index("### Bug Fixes") < out.index("### Documentation")
    assert "### Other" in out
    assert "- random non-conforming commit" in out


def test_render_empty_log() -> None:
    assert "No changes." in render([], version="v0.0.1")


def test_cli_reads_subjects_from_file(tmp_path: Path) -> None:
    log = tmp_path / "log.txt"
    log.write_text("feat: one\nfix: two\n")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(log), "--version", "v9.9.9"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "## v9.9.9" in result.stdout
    assert "- one" in result.stdout
    assert "- two" in result.stdout


def test_main_in_process(tmp_path: Path, capsys) -> None:
    log = tmp_path / "log.txt"
    log.write_text("feat(core): shiny\n")
    assert main(["--input", str(log), "--version", "v1.2.3"]) == 0
    out = capsys.readouterr().out
    assert "## v1.2.3" in out
    assert "- **core**: shiny" in out


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "HOME": str(cwd),
        },
    )


def test_git_subjects_between_tag_and_head(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git("init", "-q", cwd=repo)
    (repo / "a.txt").write_text("1")
    _git("add", ".", cwd=repo)
    _git("commit", "-q", "-m", "feat: initial release", cwd=repo)
    _git("tag", "v0.1.0", cwd=repo)
    (repo / "a.txt").write_text("2")
    _git("commit", "-q", "-am", "fix: patch the thing", cwd=repo)

    monkeypatch.chdir(repo)
    assert git_subjects("v0.1.0..HEAD") == ["fix: patch the thing"]
    # Default range resolves the previous tag automatically.
    assert git_subjects(None) == ["fix: patch the thing"]
