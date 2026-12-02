"""Static boundary tests for simulation installation metadata."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "sensetwin" / "sim"


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def _violations(folder: Path, forbidden: str) -> list[str]:
    result = []
    for path in folder.rglob("*.py"):
        for imported in _imports(path):
            if imported.startswith(forbidden):
                result.append(f"{path.relative_to(ROOT)}: {imported}")
    return sorted(result)


def test_install_does_not_import_backend_implementations() -> None:
    assert not _violations(SIM / "install", "sensetwin.sim.backends")


def test_backends_do_not_import_install_implementations() -> None:
    assert not _violations(SIM / "backends", "sensetwin.sim.install")


def test_low_level_stack_owners_are_shared_modules() -> None:
    assert (SIM / "stack_compat.py").is_file()
    assert (SIM / "upstream.py").is_file()
    assert (SIM / "install" / "models.py").is_file()
