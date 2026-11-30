"""Every name the vendored Isaac Lab imports resolves after the declared Newton compatibility bridges.

This repository does not drive the coupled step itself: `deps.newton_pad.manager_class` subclasses
`isaaclab_contrib`'s coupled MJWarp + VBD manager, and *that* manager is what calls Newton's solvers and kernels. So the
Newton a padded run executes is one package away from every import this repository writes, and the pair is held
together by a version and nothing else — `isaaclab_newton`'s own `newton[sim]==1.2.1`, overridden by `deps/pins.py`
to the `newton[sim]==1.6.0` this branch moved to.

A version is not a contract. The contract is that the vendored checkout imports names from `newton` at import time, and
a Newton that has moved or removed one of them fails at the *first scene build* rather than at the pin check — which is
the expensive place to find out. Measured on Isaac Lab 3.0.0 against Newton 1.5.1: three breaks, of which this scan
finds the first (`newton.solvers.SolverNotifyFlags`, renamed `newton.ModelFlags` in 1.5) and neither of the next two,
which are a removed `Control` attribute and a changed kernel signature rather than an import. `docs/04-hardware` §14.7
is the whole measurement; this is the part of it a scan can hold.

`tools/deps.py --check` is the neighbouring check and a different one: it asks whether the declared packages are
installed. This asks whether two of them still agree with each other, which no declaration states.

**Both ends of that seam are scanned, and the second one fails first.** The vendored packages are the half that calls
Newton on this repository's behalf. The other half is this repository itself: `deps` is the single module allowed to
reach the stack, so a Newton name it imports and Newton has moved breaks `import deps` — which is nearly everything,
`tools/deps.py` included, and that is the tool whose whole job is to report that the pair has drifted. Measured on
Newton 1.6.0: **19** imports over **9** distinct pairs, three of them private `newton._src.sensors.warp_raytrace`
modules, which carry no stability promise and are the reason this is a guard rather than an assumption.
"""

from __future__ import annotations

import ast
import importlib
import os
from collections.abc import Iterable
from pathlib import Path

import pytest

pytest.importorskip("newton")

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "thrid-party"

if not VENDOR.is_dir():
    pytest.skip("the vendored checkout is not present, so there is no import list to check", allow_module_level=True)

PACKAGES = (
    "IsaacLab/source/isaaclab_newton/isaaclab_newton",
    "IsaacLab/source/isaaclab_contrib/isaaclab_contrib",
    "IsaacLab/source/isaaclab/isaaclab",
)
"""The vendored packages that reach Newton, as paths under the vendor root."""

MEASURED_IMPORTS = 86
"""Newton names this scan found on Isaac Lab 3.0.0, across 557 files. Asserted below so the scan cannot pass empty."""

REPO_MEASURED_IMPORTS = 19
"""Newton names **this repository** imports directly. The other half of the guard; asserted for the same reason."""

SKIP_PARTS = ("thrid-party", "third-party", ".git", ".pytest_cache", "__pycache__", "runs", ".venv", "venv", "temp")
"""Directories the repository scan does not read, matching the other whole-repository scans in this suite."""

Import = tuple[Path, int, str, str]


def _is_newton_import(module: str, level: int) -> bool:
    """Whether one ``from ... import`` names Newton, rather than a sibling package that happens to be called newton.

    ``level`` is the relative-import depth, and it is the half that is easy to drop. Isaac Lab has a subpackage
    literally called ``newton`` — ``isaaclab.actuators.newton``, which holds the actuator adapter — so
    ``from .newton.adapter import NewtonActuatorSelection`` parses with ``module == "newton.adapter"`` *and* a non-zero
    level. Reading the module name alone reports a Newton name the installed Newton does not export, which is what this
    scan did until it was caught: on Isaac Lab ``release/3.0.0`` it reported one missing name, and that name was
    ``newton.adapter``, which is not a Newton module at all. It is latent on ``release/3.0.0-beta2``, whose checkout
    writes no ``from .newton`` import, which is why it went unseen for as long as it did.

    Args:
        module: The ``node.module`` of an ``ast.ImportFrom``, or ``""`` for ``from . import x``.
        level: The ``node.level`` of the same node: ``0`` is absolute, ``1`` is one dot.

    Returns:
        ``True`` only for an absolute import of Newton or of something under it.
    """
    if level:
        return False
    return module == "newton" or module.startswith("newton.")


def _newton_imports(paths: Iterable[Path]) -> list[Import]:
    """Returns every Newton import among `paths`, with the file and line it is on.

    Both forms are collected, because both break the same way: ``from newton.solvers import X`` names a symbol, and a
    bare ``import newton.solvers`` names only a module — the row carries an empty symbol for the second, and the check
    below asserts the module either way.

    A relative import is never a Newton import however its ``node.module`` reads (``_is_newton_import``).
    """
    found: list[Import] = []
    for path in sorted(paths):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if not _is_newton_import(module, node.level):
                    continue
                found.extend((path, node.lineno, module, alias.name) for alias in node.names if alias.name != "*")
            elif isinstance(node, ast.Import):
                found.extend(
                    (path, node.lineno, alias.name, "")
                    for alias in node.names
                    if _is_newton_import(alias.name, 0)
                )
    return found


def _imports() -> list[Import]:
    """Returns the vendored packages' imports: the stack that calls Newton on this repository's behalf."""
    return _newton_imports(path for relative in PACKAGES for path in (VENDOR / relative).rglob("*.py"))


def _repo_imports() -> list[Import]:
    """Returns this repository's own imports: the symbols ``deps`` asks Newton for directly, through the seam."""
    paths = []
    for directory, children, files in os.walk(ROOT):
        children[:] = [name for name in children if name not in SKIP_PARTS]
        paths.extend(Path(directory) / name for name in files if name.endswith(".py"))
    return _newton_imports(paths)


@pytest.fixture(scope="module", autouse=True)
def _runtime_compatibility():
    """Scan the same effective API the framework boots, independent of test order."""
    from deps._compat import apply
    apply()


def _exported(module: str) -> object | None:
    """Returns the module an import names, or ``None`` when it does not exist in the installed Newton."""
    try:
        return importlib.import_module(module)
    except ImportError:
        return None


def test_the_scan_reads_the_vendored_checkout() -> None:
    """A scan that matched nothing would pass, so its input is asserted rather than assumed."""
    assert all((VENDOR / relative).is_dir() for relative in PACKAGES), "a vendored package this scan reads is missing"
    imports = _imports()
    assert len(imports) >= MEASURED_IMPORTS, (
        f"the scan found {len(imports)} newton imports where {MEASURED_IMPORTS} were measured, so it is not reading "
        "the checkout it thinks it is"
    )


def test_a_relative_import_of_a_sibling_called_newton_is_not_a_newton_import() -> None:
    """The false positive this scan shipped with, held as a case rather than left to a checkout to reproduce.

    A scan that cries wolf on a name nobody imports is one a reader learns to skip, and this one did: it reported
    ``newton.adapter`` as a Newton name this Newton does not export, when the import it came from was a *relative* one
    into a sibling package of Isaac Lab's own. The predicate is therefore asserted directly, because the checkout that
    reproduces it is not the checkout this suite currently runs.
    """
    assert _is_newton_import("newton", 0)
    assert _is_newton_import("newton.solvers", 0)
    assert _is_newton_import("newton.solvers.experimental.coupled", 0)
    assert not _is_newton_import("newton.adapter", 1), "one dot means a sibling, not Newton"
    assert not _is_newton_import("newton", 1)
    assert not _is_newton_import("isaaclab.actuators.newton.adapter", 0), "an absolute import of isaaclab is not Newton"


def test_the_repo_scan_reads_this_repository() -> None:
    """The same guard as the vendored scan's, for the same reason: a scan that matched nothing would pass."""
    assert (ROOT / "deps").is_dir(), "the scan must start at this repository root"
    imports = _repo_imports()
    assert len(imports) >= REPO_MEASURED_IMPORTS, (
        f"the scan found {len(imports)} newton imports where {REPO_MEASURED_IMPORTS} were measured, so it is not "
        "reading this repository"
    )


def test_every_name_this_repository_imports_from_newton_exists() -> None:
    """The installed Newton exports every Newton name this repository asks it for directly.

    This half fails earlier and harder than the vendored half. ``deps`` is the single seam, so a name it imports that
    Newton has moved breaks ``import deps`` itself — which is every tool, every check and every run, including the one
    whose job is to report that the pair has drifted. The vendored half at least fails inside a package someone else
    maintains.
    """
    missing: list[str] = []
    for path, line, module, name in _repo_imports():
        exported = _exported(module)
        if exported is None:
            missing.append(f"{path.relative_to(ROOT)}:{line} imports {module}")
        elif name and not hasattr(exported, name):
            missing.append(f"{path.relative_to(ROOT)}:{line} imports {module}.{name}")

    assert not missing, (
        "this repository imports a Newton name the installed Newton does not export, so the pin and the seam have "
        "drifted apart (`deps/pins.py`, `deps/_upstream.py`):\n" + "\n".join(missing)
    )


def test_every_name_the_vendored_checkout_imports_from_newton_exists() -> None:
    """The installed Newton exports every Newton name the vendored checkout imports.

    The failure this is for is a version swap: a name that moved makes the first scene build raise inside a package
    nobody edited, and the message names the symbol rather than the pin that caused it. This names the pin.

    An ``import newton`` claims no attribute, and this test asked for one *and* an empty one at that: the name it
    looked for was ``""``, so the scan reported ``imports newton.`` against a line that is satisfied by the package
    existing. The vendored half scans ``ast.Import`` as well as ``ast.ImportFrom`` — which is why the false positive
    was live here and not in the repository half below — so an empty name means what it means there: the module is the
    whole claim.
    """
    missing: list[str] = []
    for path, line, module, name in _imports():
        exported = _exported(module)
        if exported is None:
            missing.append(f"{path.relative_to(ROOT)}:{line} imports {module}")
        elif name and not hasattr(exported, name):
            missing.append(f"{path.relative_to(ROOT)}:{line} imports {module}.{name}")

    assert not missing, (
        "the vendored Isaac Lab imports a Newton name this Newton does not export, so the pin and the checkout have "
        "drifted apart (`deps/pins.py`, `docs/01-dependencies`):\n" + "\n".join(missing)
    )


def test_repo_scan_excludes_installed_packages_and_scratch(tmp_path, monkeypatch):
    """A project-local uv environment is not source owned by this repository."""
    monkeypatch.setattr(__import__(__name__, fromlist=["ROOT"]), "ROOT", tmp_path)
    source = tmp_path / "deps" / "example.py"
    source.parent.mkdir()
    source.write_text("from newton import Model\n")
    for directory in (".venv", "venv", "temp", "thrid-party"):
        external = tmp_path / directory / "external.py"
        external.parent.mkdir()
        external.write_text("from newton import NotPartOfThisRepository\n")
    assert _repo_imports() == [(source, 1, "newton", "Model")]
