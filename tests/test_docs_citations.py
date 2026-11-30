"""Every `docs/NN-*` section a file cites is a section that exists.

`docs/README.md` states the convention and says why: section headings are numbered and stable because code and tests
cite them, and a section is *retitled* rather than renumbered when its content changes. A citation names a **module** —
`docs/02-tasks §7c` — and the module is either one file (`docs/02-tasks.md`) or a directory of files (`docs/02-tasks/`)
whose `README.md` maps its sections to them. A section may move between the files of its module without touching a
citation, which is what makes the split of a long document safe.

A citation to a section that no longer exists is a reader sent nowhere, and it is invisible in review: the sentence still
reads correctly. A citation to a module that no longer exists is the same failure one level up. This scan is the check,
over every `*.md` and every `*.py` in the repository, against the headings each document actually has.
"""

from __future__ import annotations

import re
from pathlib import Path

from _repository_files import repository_files

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

HEADING = re.compile(r"^#{2,3} (\d+[a-z]?)(?:\.(\d+))?[.\s]", re.MULTILINE)
"""A numbered section heading: `## 7. The tier ladder`, `### 3.5 The camera observation group`."""

CITATION = re.compile(r"`?(?:docs/)?(\d{2}-[a-z0-9-]+)(?:\.md)?`?[`\s]*§(\d+[a-z]?)(?:\.(\d+))?")
"""A citation of a module and a section: `docs/02-tasks §7c`, `docs/07-visualization.md §4`, `§3.5`.

The `docs/` prefix and the `.md` suffix are both optional: a document inside `docs/` cites its siblings by name, and a
citation written before a module was split into a directory still names that module.
"""

Citation = tuple[str, str, str]


def _modules() -> dict[str, list[Path]]:
    """Returns each module's name mapped to the files that document it, in reading order.

    A module is `docs/NN-name.md`, or the directory `docs/NN-name/` and every `*.md` inside it.
    """
    found: dict[str, list[Path]] = {}
    for entry in sorted(DOCS.iterdir()):
        if entry.is_dir() and re.fullmatch(r"\d{2}-[a-z0-9-]+", entry.name):
            found[entry.name] = sorted(entry.rglob("*.md"))
        elif entry.is_file() and re.fullmatch(r"\d{2}-[a-z0-9-]+\.md", entry.name):
            found[entry.stem] = [entry]
    return found


def _sections(text: str) -> set[str]:
    """Returns the section numbers a document states, majors and `major.minor` alike."""
    found: set[str] = set()
    for major, minor in HEADING.findall(text):
        found.add(major)
        if minor:
            found.add(f"{major}.{minor}")
    return found


def _texts() -> list[Path]:
    """Returns every Markdown and Python file of this repository."""
    return repository_files(ROOT)


def _citations(text: str) -> list[tuple[Citation, int]]:
    """Returns every citation a text makes, each with the 1-based line it is on."""
    found: list[tuple[Citation, int]] = []
    for match in CITATION.finditer(text):
        found.append(((match.group(1), match.group(2), match.group(3) or ""), text[: match.start()].count("\n") + 1))
    return found


def _printable(citation: Citation) -> str:
    """Returns a citation as it is written, for a failure message."""
    module, major, minor = citation
    return f"{module} §{'.'.join(filter(None, (major, minor)))}"


def test_every_cited_section_exists() -> None:
    """A citation resolves to a numbered heading in the module it names.

    A minor section (`§3.5`) is accepted when either `3.5` or `3` is a heading, because a document may cite a section
    family as a whole, and a lettered section (`§7c`) when the document states `7c` or `7`.
    """
    modules = _modules()
    stated = {
        name: set().union(*(_sections(path.read_text(encoding="utf-8")) for path in paths))
        for name, paths in modules.items()
    }
    dangling: list[str] = []
    checked = 0
    for path in _texts():
        text = path.read_text(encoding="utf-8", errors="replace")
        for citation, line in _citations(text):
            module, major, minor = citation
            if module not in stated:
                continue
            checked += 1
            keys = {major, f"{major}.{minor}"} if minor else {major}
            if not keys & stated[module]:
                dangling.append(f"{path.relative_to(ROOT)}:{line} cites {_printable(citation)}")

    assert checked > 100, f"the scan found only {checked} citations, so it is not reading the documents"
    assert not dangling, "a citation points at a section the module does not state:\n" + "\n".join(dangling)


def test_every_cited_module_exists() -> None:
    """A citation names a module this repository documents, so a moved document is loud rather than skipped.

    Without this, a citation to `docs/09-policy.md` after the document became `docs/09-policy/` would be skipped by the
    check above and the reader sent to a file that is gone.
    """
    modules = _modules()
    unknown: list[str] = []
    for path in _texts():
        text = path.read_text(encoding="utf-8", errors="replace")
        for citation, line in _citations(text):
            if citation[0] not in modules:
                unknown.append(f"{path.relative_to(ROOT)}:{line} cites {_printable(citation)}")

    assert not unknown, "a citation names a module with no document:\n" + "\n".join(unknown)


def test_a_section_number_is_stated_by_one_file() -> None:
    """Inside a module split into files, a section lives in exactly one of them.

    The union of a directory's headings is what a citation resolves against, so a section stated twice would make the
    union look complete while one of the two files said something else.
    """
    duplicated: list[str] = []
    for name, paths in _modules().items():
        if len(paths) < 2:
            continue
        seen: dict[str, str] = {}
        for path in paths:
            for section in sorted(_sections(path.read_text(encoding="utf-8"))):
                holder = seen.get(section)
                if holder and holder != path.name:
                    duplicated.append(f"{name} §{section} is stated in both {holder} and {path.name}")
                seen[section] = path.name
    assert not duplicated, "a section number is stated twice in one module:\n" + "\n".join(duplicated)
