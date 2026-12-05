"""Architecture checks for runtime and environment visualization edges."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "sensetwin"


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def _forbidden(folder: Path, prefix: str) -> list[str]:
    failures = []
    for path in folder.rglob("*.py"):
        for imported in _imports(path):
            if imported.startswith(prefix):
                failures.append(f"{path.relative_to(ROOT)}: {imported}")
    return sorted(failures)


def test_runtime_does_not_import_visualization() -> None:
    failures = _forbidden(
        PACKAGE / "runtime",
        "sensetwin.learning.visualization",
    )
    assert not failures, "\n".join(failures)


def test_environments_do_not_import_visualization() -> None:
    failures = _forbidden(
        PACKAGE / "envs",
        "sensetwin.learning.visualization",
    )
    assert not failures, "\n".join(failures)


def test_camera_frame_helpers_do_not_import_learning() -> None:
    path = PACKAGE / "sensors" / "vision" / "camera_frames.py"
    assert not any(
        imported.startswith("sensetwin.learning")
        for imported in _imports(path)
    )


def test_visualizer_owner_is_in_low_level_simulation() -> None:
    assert (PACKAGE / "sim" / "visualizers.py").is_file()
    facade = PACKAGE / "learning" / "visualization" / "__init__.py"
    assert "from sensetwin.sim.visualizers import" in facade.read_text(
        encoding="utf-8"
    )
    assert not (PACKAGE / "learning" / "visualization" / "viewer.py").exists()
