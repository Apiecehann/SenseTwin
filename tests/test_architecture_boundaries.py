"""Architecture scans for the canonical package boundaries."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "sensetwin"


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def _violations(source: Path, forbidden: tuple[str, ...]) -> list[str]:
    failures: list[str] = []
    for path in source.rglob("*.py"):
        for imported in _imports(path):
            if imported.startswith(forbidden):
                relative = path.relative_to(REPO_ROOT)
                failures.append(f"{relative}: {imported}")
    return sorted(failures)


def test_sim_depends_on_no_higher_layer() -> None:
    source = PACKAGE_ROOT / "sim"
    forbidden = (
        "sensetwin.content",
        "sensetwin.envs",
        "sensetwin.learning",
        "sensetwin.robots",
        "sensetwin.runtime",
        "sensetwin.sensors",
    )
    failures: list[str] = []
    for path in (source / "install", source / "backends"):
        failures.extend(_violations(path, forbidden))
    failures.extend(_violations_for_files((source / "config.py",), forbidden))
    assert not failures, "\n".join(sorted(set(failures)))


def test_content_does_not_select_tasks_or_execute_runs() -> None:
    failures = _violations(
        PACKAGE_ROOT / "content",
        ("sensetwin.envs", "sensetwin.runtime"),
    )
    assert not failures, "\n".join(failures)


def test_envs_do_not_depend_on_execution_runtime() -> None:
    failures = _violations(PACKAGE_ROOT / "envs", ("sensetwin.runtime",))
    assert not failures, "\n".join(failures)


def _violations_for_files(
    paths: tuple[Path, ...],
    forbidden: tuple[str, ...],
) -> list[str]:
    failures: list[str] = []
    for path in paths:
        for imported in _imports(path):
            if imported.startswith(forbidden):
                failures.append(f"{path.relative_to(REPO_ROOT)}: {imported}")
    return sorted(failures)
