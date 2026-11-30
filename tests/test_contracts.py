"""A contract is defined in its own module's `interfaces.py`.

`AGENTS.md` states the rule: a contract lives in `interfaces/` at the root **iff** two or more sibling modules depend on
it, and otherwise it lives in `<module>/interfaces.py`. Counting the dependents outside `tools/` — the tool layer that
drives every module, not one of the eleven modules themselves — no contract here has two: `Controller`, `ModelPolicy`,
`DatasetWriter`, `DatasetReader` and `Task` are each depended on by the module that owns them and by the tools that
drive that module. So each lives in its owner's `interfaces.py`, and there is no root `interfaces/` package to create.

This scan is that rule. It reads **definitions** — `class X(Protocol)`, `class X(ABC)`, `class X(abc.ABC)` — and not
mentions, because a package naming a contract is how it publishes one: `export/__init__.py` naming `DatasetWriter` is a
re-export and not a second definition. What it refuses is a contract defined in a module's implementation file, which is
where four of the five lived before this rule: `control/base.py` held the protocol beside its two fixtures,
`export/writers/__init__.py` and `export/readers/__init__.py` held one each beside their registries, and
`policy/base.py` and `tasks/task.py` were contract files under a name that said nothing about it.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODULES: tuple[str, ...] = (
    "assets",
    "control",
    "deps",
    "export",
    "hardware",
    "logger",
    "policy",
    "recording",
    "runtime",
    "tasks",
    "tools",
    "visualization",
)
"""The modules this repository owns, by top-level import name: the same list `tests/test_module_boundaries.py` scans."""

CONTRACT = re.compile(r"^class (\w+)\(([^)]*)\):", re.MULTILINE)
"""A class definition with a base list, read from column 0 so an illustration inside a docstring is not a definition."""

BASES = ("Protocol", "ABC", "abc.ABC")
"""What makes a class a contract rather than an implementation."""


def _contracts() -> list[tuple[Path, str]]:
    """Returns every contract this repository defines, as its file and its class name."""
    found: list[tuple[Path, str]] = []
    for module in MODULES:
        for path in sorted((ROOT / module).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            for name, bases in CONTRACT.findall(text):
                if any(base.strip() in BASES for base in bases.split(",")):
                    found.append((path, name))
    return found


def test_the_scan_reads_the_contracts() -> None:
    """A scan that found nothing would pass, so its input is asserted rather than assumed."""
    found = _contracts()
    assert len(found) >= 5, f"the scan found only {len(found)} contracts, so it is not reading the modules"
    assert {name for _, name in found} >= {"Controller", "DatasetReader", "DatasetWriter", "ModelPolicy", "Task"}


def test_every_contract_is_defined_in_an_interfaces_module() -> None:
    """A contract in an implementation file is a contract whose home a reader has to guess."""
    stray = [
        f"{path.relative_to(ROOT).as_posix()} defines {name}"
        for path, name in _contracts()
        if path.name != "interfaces.py"
    ]
    assert not stray, (
        "a contract is defined outside its module's interfaces.py, which is where `AGENTS.md` says it lives "
        "(and where a root interfaces/ package would hold it only if two or more sibling modules depended on it):\n"
        + "\n".join(stray)
    )
