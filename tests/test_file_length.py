"""A code file stays under 500 lines, and the ones that do not are listed here until they are split.

The limit is on **files**, not on subjects or on how much a module owns: a subject that needs 900 lines needs two files
whose names say which half is which, and a reader looking for one of them can then find it. What the limit buys is that
a question about the code is answered by a file short enough to read whole — the same reason `docs/README.md` keeps a
document under 200 lines (Conventions), where a document is prose and a code file carries the docstrings as well.

Why 500 and not 200: a module here states its own rules in the docstring of the constant that carries them, so a fair
share of any of these files is prose a reader is meant to read. 500 leaves a file with several such constants and their
implementations and still short enough to hold in the head; it is a round number and it is the one this scan enforces.

`GRANDFATHERED` is the debt: the files that were over the limit when the scan landed. It is a list to **erase from**,
never to add to — splitting a file means deleting its line here in the same commit, and a name that is left behind after
the file is under the limit fails `test_the_list_shrinks_as_the_files_are_split`, so the list cannot rot into a
permanent exemption. A file that arrives over the limit and is not listed fails immediately: the rule is new, and no new
debt is taken on while the old is paid.
"""

from __future__ import annotations

from pathlib import Path

from _repository_files import repository_files

ROOT = Path(__file__).resolve().parents[1]

LIMIT = 500
"""The most lines a code file may have [lines]. `AGENTS.md` states the same number as a rule."""

GRANDFATHERED: frozenset[str] = frozenset(
    {
    }
)
"""Every code file still over `LIMIT` when this scan landed [-].

The comment beside each is the length it measured then, so a reader can see how much of the debt is one file and how
much is one topic. The count is not asserted: a file is on this list because it is over the limit, not because of a
number that was true the day the list was written.
"""


def _sources() -> list[Path]:
    """Returns every Python file of this repository, the checkout and the scratch directories aside, sorted."""
    return repository_files(ROOT, (".py",))


def _relative(path: Path) -> str:
    """Returns a path relative to the repository root, in the form `GRANDFATHERED` spells it."""
    return path.relative_to(ROOT).as_posix()


def _over() -> dict[str, int]:
    """Returns the length of every code file over `LIMIT`, keyed by its repository-relative path."""
    lengths = ((_relative(path), len(path.read_text(encoding="utf-8").splitlines())) for path in _sources())
    return {name: length for name, length in lengths if length > LIMIT}


def test_the_scan_reads_the_repository() -> None:
    """A scan that read nothing would pass, so its input is asserted rather than assumed."""
    sources = _sources()
    assert len(sources) > 250, f"the scan found only {len(sources)} Python files, so it is not reading the repository"
    assert any(path.name == "test_file_length.py" for path in sources)


def test_the_limit_is_the_stated_five_hundred() -> None:
    """The number is the rule. Lowering it is a change to this file; raising it is a change to the rule."""
    assert LIMIT == 500, "a code file's ceiling is 500 lines (AGENTS.md); raising it is a decision, not an edit"


def test_no_code_file_is_over_the_limit_that_is_not_listed() -> None:
    """A new file over the limit fails here, and a listed file is left to the next split."""
    unlisted = sorted((name, length) for name, length in _over().items() if name not in GRANDFATHERED)
    assert not unlisted, (
        f"a code file is over {LIMIT} lines and is not grandfathered, so there is no reason for it to be:\n"
        + "\n".join(f"  {length:5d}  {name}" for name, length in unlisted)
        + "\nSplit it by subject into files under the limit, in this commit: the list above is the debt that predates "
        "the rule, and nothing is added to it."
    )


def test_the_list_shrinks_as_the_files_are_split() -> None:
    """A line left behind after its file was split is an exemption nobody is using, and it hides the next one."""
    over = _over()
    stale = sorted(name for name in GRANDFATHERED if name not in over)
    assert not stale, (
        "these files are no longer over the limit, so they are not exceptions to it — delete their lines from "
        "GRANDFATHERED in the commit that split them:\n" + "\n".join(f"  {name}" for name in stale)
    )
