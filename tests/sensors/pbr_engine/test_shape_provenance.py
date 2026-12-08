"""Declared shape trust, fallback warnings and the geometry audit report."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
    apply_scene_geometry)
from sensetwin.sensors.audio.pbr_engine.geometry_warnings import (
    GeometryAuditWarning, GeometryFallbackWarning, GeometryEvidenceWarning)
from fixtures import SR, observation

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "audit_acoustic_geometry.py"


def bodies(shape=None):
    """Resolved body table; ``shape`` declares (or omits) the specimen shape."""
    specimen = {"dims_m": (0.06, 0.05, 0.04), "material": "hardwood",
                "basis": "usda", "prim": "/scene/specimen"}
    if shape is not None:
        specimen["shape"] = shape
    return {"specimen": specimen,
            "support": {"dims_m": (0.30, 0.20, 0.02), "shape": "flat_plate",
                        "material": "wood_medium", "basis": "usda",
                        "prim": "/scene/support"}}


def apply(shape=None, *, audit=False):
    obs = observation("wood")
    obs.audit_geometry = audit
    apply_scene_geometry(obs, bodies(shape), {}, {})
    return obs


def test_declared_shape_is_trusted_without_warnings():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obs = apply("solid_cylinder")
    shape_warnings = [item for item in caught
                      if issubclass(item.category, GeometryEvidenceWarning)]
    assert shape_warnings == []
    assert obs.primary_shape == "solid_cylinder"
    assert obs.primary_shape_source == "declared"
    assert obs.geometry_audit == ()


def test_missing_shape_warns_with_fallback_provenance():
    with pytest.warns(GeometryFallbackWarning) as caught:
        obs = apply()
    assert obs.primary_shape_source == "fallback"
    assert obs.primary_shape == "solid_block"
    messages = " ".join(str(item.message) for item in caught)
    assert "primary" in messages


def test_audit_reports_unknown_declared_shape_but_keeps_it():
    with pytest.warns(GeometryAuditWarning) as caught:
        obs = apply("wobbly_heirloom", audit=True)
    assert obs.primary_shape == "wobbly_heirloom"
    assert obs.primary_shape_source == "declared"
    assert len(obs.geometry_audit) == 1
    assert "wobbly_heirloom" in caught[0].message.args[0]


def test_audit_is_off_by_default():
    obs = apply("wobbly_heirloom")
    assert obs.geometry_audit == ()
    assert obs.audit_geometry is False


def test_audit_script_requires_a_release_root(tmp_path):
    env = dict(os.environ)
    env.pop("SENSETWIN_SONIC_BENCH_ROOT", None)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "tests" / "sensors" / "pbr_engine")])
    result = subprocess.run([sys.executable, str(SCRIPT)], env=env,
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert "SENSETWIN_SONIC_BENCH_ROOT" in result.stderr


def test_audit_script_reports_missing_and_unknown_shapes(tmp_path):
    manifest_dir = tmp_path / "channel-release" / "manifests"
    manifest_dir.mkdir(parents=True)
    slots = [
        {"id": "P1/01_tap", "variant": "A",
         "scene_bodies": {"specimen": {"shape": "solid_block"},
                          "support": {"shape": "flat_plate"}}},
        {"id": "P1/02_chime", "variant": "B",
         "scene_bodies": {"specimen": {}, "support": {"shape": "flat_plate"}}},
        {"id": "P1/03_box_lid", "variant": "C",
         "scene_bodies": {"specimen": {"shape": "sparkle_box"},
                          "support": {"shape": "flat_plate"}}},
    ]
    manifest = manifest_dir / "release.json"
    manifest.write_text(json.dumps({"slots": slots}), encoding="utf-8")
    report = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(tmp_path), "--json",
         str(report)],
        capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH=str(ROOT)))
    assert result.returncode == 1
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["rows"] == 3
    issues = {(item["issue"], item["row"]) for item in payload["findings"]}
    assert ("fallback_shape", "P1/02_chime:B") in issues
    assert ("unknown_shape", "P1/03_box_lid:C") in issues


def test_audit_script_passes_a_fully_declared_tree(tmp_path):
    manifest_dir = tmp_path / "channel-release" / "manifests"
    manifest_dir.mkdir(parents=True)
    slot = {"id": "P1/01_tap", "variant": "A",
            "scene_bodies": {"specimen": {"shape": "solid_block"},
                             "support": {"shape": "flat_plate"}}}
    (manifest_dir / "release.json").write_text(
        json.dumps({"tasks": [slot]}), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(tmp_path)],
        capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH=str(ROOT)))
    assert result.returncode == 0
    assert "[GEOMETRY AUDIT] 1 manifest rows, 0 findings" in result.stdout

