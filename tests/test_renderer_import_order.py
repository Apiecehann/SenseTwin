"""`pxr` is imported before the RTX runtime, in every file that asks for the runtime at all.

`docs/01-dependencies` §4 states why: `import ovrtx` points `PXR_PLUGINPATH_NAME` at the USD the runtime bundles, and a
process that builds a `Usd.Stage` *after* that can no longer find usd-core's own package resolvers. `deps/ovrtx_renderer.py`
imports `pxr.Usd` first for exactly that reason, and this is the scan over everything else - the seam can only guarantee
the order of a file it owns.

**It is a rule about order, so a file can break it without a test in that file failing.** Measured: one process carrying
`tests/deps/test_ovrtx_backend.py` - which asked for the runtime at its own module scope and for nothing before it -
beside `tests/hardware` turned **13** of those two directories' tests into `Could not find plugin for package resolver
Usd_UsdzResolver`, a scene build reporting a layer it cannot read, which is a long way from the cause. Whether the
suite's two workers pair those two files is luck, which is what a scan is for.

**And it is `pxr.Usd` that has to come first, not the package.** Measured on that same pairing: nothing before the
runtime leaves **13** failures, `pytest.importorskip("pxr")` leaves **6** of them, and `pytest.importorskip("pxr.Usd")`
leaves none (**410 passed, 1 skipped**). The registry is built from the plugin paths as they stand when the module that
needs them loads, so importing the package alone is not the import this rule is about.

The scan reads a file's **module-level** imports and asks only about their order. An import inside a function runs after
the module has finished importing, so it cannot come first by accident; an import at module scope can, and
`pytest.importorskip("ovrtx")` is one of those whether it is written as a statement or assigned.
"""

from __future__ import annotations

import ast
from pathlib import Path

from _repository_files import repository_files

ROOT = Path(__file__).resolve().parents[1]

RUNTIME = ("isaaclab_ov", "ovrtx")
"""The RTX runtime's top-level import names [-]: what has to come after `pxr`."""

PXR = "pxr.Usd"
"""The module whose import has to come first [-]: `docs/01-dependencies` §4, and importing the `pxr` package alone
leaves failures behind - measured, **6** of them on the pairing the docstring above records."""


def _sources() -> list[Path]:
    """Returns every Python source of this repository, sorted by path."""
    return repository_files(ROOT, (".py",))


def _asked_for(node: ast.stmt) -> tuple[int, str] | None:
    """Returns the `(line, name)` of a module-level `pytest.importorskip("name")`, or `None` for another statement."""
    value: ast.expr | None = None
    if isinstance(node, ast.Expr):
        value = node.value
    elif isinstance(node, (ast.Assign, ast.AnnAssign)):
        value = node.value
    if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Attribute):
        return None
    if value.func.attr != "importorskip" or not value.args:
        return None
    name = value.args[0]
    if not isinstance(name, ast.Constant) or not isinstance(name.value, str):
        return None
    return node.lineno, name.value


def _module_imports(path: Path) -> list[tuple[int, str]]:
    """Returns a file's module-level imports as `(line, dotted name)` pairs, in the order they are written.

    `from pxr import Usd` and `import pxr.Usd` are the same import for this rule, so both the module and each name it
    brings in are recorded - the first form names `pxr` and then `pxr.Usd`.
    """
    found: list[tuple[int, str]] = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append((node.lineno, node.module))
            found.extend((node.lineno, f"{node.module}.{alias.name}") for alias in node.names)
        else:
            asked = _asked_for(node)
            if asked is not None:
                found.append(asked)
    return found


def _under(name: str, root: str) -> bool:
    """Returns whether an imported dotted name is `root` itself or something below it."""
    return name == root or name.startswith(f"{root}.")


def test_pxr_is_imported_before_the_rtx_runtime() -> None:
    """No file asks for the runtime before it has asked for `pxr`."""
    offenders: list[str] = []
    checked = 0
    for path in _sources():
        imports = _module_imports(path)
        runtime = next((line for line, name in imports if any(_under(name, root) for root in RUNTIME)), None)
        if runtime is None:
            continue
        checked += 1
        pxr = next((line for line, name in imports if _under(name, PXR)), None)
        if pxr is None or pxr > runtime:
            offenders.append(f"{path.relative_to(ROOT).as_posix()}:{runtime}")

    assert checked > 0, (
        "the scan found no file that asks for the RTX runtime, so it is not reading this repository's sources at all"
    )
    assert not offenders, (
        "these files ask for the RTX runtime at or before their `pxr` import, which costs the process usd-core's own "
        "package resolvers and shows up later as a layer a scene build cannot read (docs/01-dependencies §4):\n"
        + "\n".join(offenders)
    )
