"""The captured physics region is Warp-only.

A scene build's graph is recorded inside ``NewtonManager``'s step: solver
kernels, the PhysicsManager's post-actuator callbacks, and the Newton sensors'
own update. SenseTwin's capture window (see
``sensetwin/sim/backends/newton_capture.py``) is defensive about that body —
it records on a non-blocking stream and routes torch onto it — but the body
itself is meant to need none of that: Warp kernels only.

These checks hold the half of that invariant a scan can prove: no SenseTwin
callback registered into the step imports or calls torch, and the vendored
manager's captured bodies do not reach for it. The dynamic half — an actual
scene build recorded through Warp's own window — is
``tests/sim/test_capture_audit.py``, which needs a GPU and a scene.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "sensetwin"
VENDORED_MANAGER = (
    REPO_ROOT
    / "thrid-party"
    / "IsaacLab"
    / "source"
    / "isaaclab_newton"
    / "isaaclab_newton"
    / "physics"
    / "newton_manager.py"
)

CALLBACK_REGISTRATIONS = (
    "register_post_actuator_callback",
    "register_state_force_callback",
    "register_post_step_callback",
)
"""The PhysicsManager hooks whose callbacks run inside the recorded step."""

CAPTURED_BODIES = (
    "_stage_body_forces",
    "_apply_staged_body_forces",
    "_run_solver_substeps",
    "_update_sensors",
    "_simulate_full",
    "_simulate_physics_only",
)
"""The manager methods the captured graph is made of."""


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _imports(tree: ast.Module) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def _torch_uses(node: ast.AST) -> list[int]:
    """Returns the lines that reach into ``torch`` from ``node``."""
    lines: list[int] = []
    for child in ast.walk(node):
        if not isinstance(child, ast.Attribute):
            continue
        if isinstance(child.value, ast.Name) and child.value.id == "torch":
            lines.append(child.lineno)
    return sorted(lines)


def _method(tree: ast.Module, owner: str, name: str) -> ast.FunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == owner:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    return None


def _registering_modules() -> list[Path]:
    """Returns the SenseTwin modules that hand a callback to the physics step."""
    found: set[Path] = set()
    for path in PACKAGE_ROOT.rglob("*.py"):
        for node in ast.walk(_tree(path)):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Attribute) and (
                node.func.attr in CALLBACK_REGISTRATIONS
            ):
                found.add(path)
                break
    return sorted(found)


def test_physics_callbacks_never_reach_for_torch() -> None:
    """A callback that runs inside the recorded step may only launch Warp work."""
    modules = _registering_modules()
    assert modules, "no in-step callback was found; the scan stopped covering it"
    for path in modules:
        tree = _tree(path)
        assert "torch" not in _imports(tree), path
        assert not _torch_uses(tree), path


def test_vendored_captured_bodies_never_reach_for_torch() -> None:
    """A vendored bump must not put a torch call into the recorded step."""
    tree = _tree(VENDORED_MANAGER)
    for name in CAPTURED_BODIES:
        body = _method(tree, "NewtonManager", name)
        assert body is not None, name
        assert not _torch_uses(body), f"NewtonManager.{name}: {_torch_uses(body)}"
