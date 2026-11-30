"""No file of this repository cites a path under `runs/`, which is not tracked.

`runs/` is the root every tool writes its runs into (`--run-root`, `README.md`), and `.gitignore` excludes it — by design,
because a run is a hundred megabytes of somebody's GPU time and not repository content. So a **citation** of a path inside
it is a citation of a file the reader does not have: a measurement script, a video, a checkpoint, or a config.

That is not hypothetical. Probes in `runs/` once carried the evidence for derived constants all over `hardware/`,
`tasks/`, `control/` and `visualization/` — a wrist mount, a palm clearance, a cup's wall, a ray-agreement error, an
encoder's load time — and a reader who cloned this repository could not check a single one of those numbers. What a claim
is cited by instead is the convention `docs/README.md` states: the **committed** tool or test that measures it, or, where
the measuring script was scratch, the method in words.

This scan is the guard. A citation here is a backticked path under the run root — the way this repository writes
one — so a path buried in the middle of a backticked command line is a command and not a citation. What stays allowed is
the run root itself, a placeholder under it (`runs/<task>/<run>`, which is where the reader's own runs go), and a tool's
own default output. `tests/test_docs_citations.py` is the same idea for section citations.
"""

from __future__ import annotations

import re
from pathlib import Path

from _repository_files import repository_files

import pytest

ROOT = Path(__file__).resolve().parents[1]

CITED = re.compile(r"`{1,2}(runs/[^\s`]*)")
"""A backticked path under the run root, which is how a citation here is written."""

DEFAULT_OUTPUTS = ("runs/videos", "runs/deps.json", "runs/format_measure")
"""Paths a tool writes without being asked to: a citation of one is a citation of this repository's own default."""


def _texts() -> list[Path]:
    """Returns every Markdown and Python file of this repository, the run root aside."""
    return repository_files(ROOT)


def _allowed(token: str) -> bool:
    """Returns whether a `runs/` path may appear in a document.

    The run root, a tool's own default output, and a `<placeholder>` — the reader's own runs, which is what a command
    example is written with — are all a reader can act on. Anything else names a file only this checkout had.
    """
    if token == "runs/" or token in DEFAULT_OUTPUTS:
        return True
    first = token[len("runs/") :].split("/", 1)[0]
    return first.startswith("<") or first == "..."


@pytest.mark.parametrize(
    "token", ["runs/<task>/<run>", "runs/.../datasets.json", "runs/", "runs/videos", "runs/deps.json"]
)
def test_a_reader_can_act_on_the_paths_that_are_allowed(token: str) -> None:
    """The three forms that stay: a placeholder, the root itself, and a default a tool writes."""
    assert _allowed(token)


@pytest.mark.parametrize(
    "token",
    ["runs/probe_wrist_mounts.py", "runs/ab_recording.ps1", "runs/videos/cube-plate/", "runs/export_short.yml"],
)
def test_a_path_nobody_else_has_is_refused(token: str) -> None:
    """The forms that were cited before this scan existed, each of which sent a reader to a file they did not have."""
    assert not _allowed(token)


def test_the_scan_reads_the_repository() -> None:
    """A scan that matched nothing would pass, so its input is asserted rather than assumed."""
    files = _texts()
    assert len(files) > 150, f"the scan found only {len(files)} files, so it is not reading the repository"
    assert any(path.name == "README.md" for path in files)


def test_no_document_cites_a_path_under_the_run_root() -> None:
    """Every backticked `runs/` path is a placeholder, the root, or a tool's own default output."""
    offenders: list[str] = []
    for path in _texts():
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in CITED.finditer(text):
            if not _allowed(match.group(1)):
                line = text[: match.start()].count("\n") + 1
                offenders.append(f"{path.relative_to(ROOT)}:{line} cites {match.group(1)}")

    assert not offenders, (
        "a document cites a path under `runs/`, which is not tracked, so no reader has it — cite the committed tool or "
        "test that measured the number, or state the method in words (`docs/README.md`, Conventions):\n"
        + "\n".join(offenders)
    )
