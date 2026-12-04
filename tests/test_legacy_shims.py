"""The first refactor keeps old Python import paths as explicit shims."""

from __future__ import annotations

import ast
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_every_explicit_shim_forwards_canonical_objects() -> None:
    pairs = _shim_pairs()
    assert len(pairs) > 50
    script = """
import importlib
import json
import sys
from types import ModuleType

issues = []
for legacy, canonical in json.loads(sys.argv[1]):
    try:
        legacy_module = importlib.import_module(legacy)
        canonical_module = importlib.import_module(canonical)
    except Exception as exc:
        issues.append(f"{legacy} -> {canonical}: import failed: {exc}")
        continue
    if not getattr(legacy_module, "__deprecated__", False):
        issues.append(f"{legacy} is not marked as deprecated")
    if getattr(legacy_module, "__replacement__", None) != canonical:
        issues.append(f"{legacy} does not name {canonical} as its replacement")
    names = canonical_module.__all__ if hasattr(
        canonical_module, "__all__"
    ) else [
        name
        for name, value in vars(canonical_module).items()
        if not name.startswith("_") and not isinstance(value, ModuleType)
    ]
    for name in names:
        if not hasattr(legacy_module, name):
            issues.append(f"{legacy} missing {name}")
            continue
        if getattr(legacy_module, name) is not getattr(
            canonical_module,
            name,
        ):
            issues.append(f"{legacy}.{name} is not canonical {name}")

if issues:
    print("\\n".join(issues))
    raise SystemExit(1)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-c", script, json.dumps(pairs)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_named_legacy_aliases_keep_identity() -> None:
    pairs = (
        ("sensetwin.sim.config", "InstanceCfg", "sensetwin.sim.runtime.cfg"),
        ("sensetwin.runs", "RunDir", "sensetwin.sim.logger"),
        (
            "sensetwin.runtime.runner.run_task_args",
            "parser",
            "sensetwin.envs.runner.run_task_args",
        ),
        (
            "sensetwin.envs.scenes.construction",
            "_SceneBuild",
            "sensetwin.envs.env_scene",
        ),
        (
            "sensetwin.envs.scenes.refinement",
            "refine_workpiece",
            "sensetwin.sim.deps.stage_audio",
        ),
        (
            "sensetwin.envs.scenes.lighting",
            "light_workpiece",
            "sensetwin.sim.deps.stage_tap",
        ),
    )
    for canonical, name, legacy in pairs:
        expected = getattr(importlib.import_module(canonical), name)
        actual = getattr(importlib.import_module(legacy), name)
        assert actual is expected


def test_class_type_strings_resolve_through_legacy_shims() -> None:
    class_paths = (
        ("sensetwin.sim.deps.newton_audio_tap:NewtonAudioTapManager", "manager_class"),
        ("sensetwin.sim.deps.newton_audio_soft:NewtonCoupledAudioSoftManager", "audio_manager"),
        ("sensetwin.sim.deps.daily_cloth:NewtonClothManager", "cloth_manager"),
    )
    for class_path, prepare_name in class_paths:
        module_name, class_name = class_path.split(":")
        module = importlib.import_module(module_name)
        getattr(module, prepare_name)()
        assert getattr(module, class_name) is not None


def _shim_pairs() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for path in (ROOT / "sensetwin").rglob("*.py"):
        canonical = _canonical_for(path)
        if canonical is not None:
            pairs.append((_module_name(path), canonical))
    return pairs


def _canonical_for(path: Path) -> str | None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Expr):
            continue
        call = node.value
        if not isinstance(call, ast.Call):
            continue
        if not isinstance(call.func, ast.Name):
            continue
        if call.func.id not in {"forward", "forward_split"}:
            continue
        if len(call.args) < 2:
            continue
        target = call.args[1]
        if isinstance(target, ast.Constant):
            return str(target.value)
    return None


def _module_name(path: Path) -> str:
    relative = path.relative_to(ROOT).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)
