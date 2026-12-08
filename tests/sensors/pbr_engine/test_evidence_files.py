"""Evidence file roles: the naming convention and its declared overrides."""
from __future__ import annotations

import hashlib
import json

import pytest

from sensetwin.sensors.audio.pbr_engine.extraction.evidence_paths import (
    _find_evidence_files,
)


def _folder(tmp_path):
    """An evidence folder holding one variant."""
    folder = tmp_path / "evidence"
    folder.mkdir()
    return folder


def _spec(folder, selection: dict) -> None:
    """A physical specification naming the documents of a variant."""
    (folder / "physical_spec.json").write_text(
        json.dumps({"variants": selection}), encoding="utf-8")


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_a_missing_variant_config_falls_back_to_the_scene_template(tmp_path):
    folder = _folder(tmp_path)
    (folder / "B_config.json").write_text("{}", encoding="utf-8")
    found = _find_evidence_files(tmp_path, {"evidence_dir": str(folder),
                                            "variant": "A"})
    assert "config_json" not in found
    assert found["scene_template_config"].name == "B_config.json"


def test_reserved_names_do_not_become_the_variant_document(tmp_path):
    folder = _folder(tmp_path)
    for name in ("A_summary.json", "A_trajectory.json", "A_config.json"):
        (folder / name).write_text("{}", encoding="utf-8")
    found = _find_evidence_files(tmp_path, {"evidence_dir": str(folder),
                                            "variant": "A"})
    assert "variant_json" not in found


def test_an_unnamed_sibling_becomes_the_variant_document(tmp_path):
    folder = _folder(tmp_path)
    for name in ("A_x.json", "A_y.json"):
        (folder / name).write_text("{}", encoding="utf-8")
    found = _find_evidence_files(tmp_path, {"evidence_dir": str(folder),
                                            "variant": "A"})
    assert found["variant_json"].name == "A_y.json"


def test_a_physical_spec_digest_is_enforced(tmp_path):
    folder = _folder(tmp_path)
    selected = folder / "A_events.json"
    selected.write_bytes(b"events")
    _spec(folder, {"A": {"evidence_json": "A_events.json",
                         "evidence_json_sha256": "0" * 64}})
    with pytest.raises(ValueError):
        _find_evidence_files(tmp_path, {"evidence_dir": str(folder),
                                        "variant": "A"})
    _spec(folder, {"A": {"evidence_json": "A_events.json",
                         "evidence_json_sha256": _digest(b"events")}})
    found = _find_evidence_files(tmp_path, {"evidence_dir": str(folder),
                                            "variant": "A"})
    assert found["variant_json"] == selected


def test_declared_files_win_and_missing_ones_are_dropped(tmp_path):
    folder = _folder(tmp_path)
    (folder / "A_config.json").write_text("{}", encoding="utf-8")
    found = _find_evidence_files(tmp_path, {
        "evidence_files": {"config_json": str(folder / "A_config.json"),
                           "states_npz": str(folder / "gone.npz")},
        "evidence_dir": str(folder), "variant": "A"})
    assert set(found) == {"config_json"}
