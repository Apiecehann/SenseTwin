"""The evidence file naming convention: which role each name plays."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


_EVIDENCE_SUFFIXES = (
    ("_states.npz", "states_npz"),
    ("_wave_e.json", "recording_window"),
    ("_control_trace.json", "control_trace"),
    ("_motion.csv", "motion_csv"),
    ("_motion.json", "motion_json"),
    ("_appearance.json", "appearance_json"),
)


_RESERVED_SUFFIXES = (
    "_config.json", "_control_trace.json", "_protocol.json", "_summary.json",
    "_appearance.json", "_motion.json", "_trajectory.json", "_wave_e.json",
)


_EXACT_SLOTS = (("protocol_json", "_protocol.json"), ("variant_json", ".json"))


_SPEC_SELECTIONS = (
    ("evidence_json", "variant_json", "evidence_json_sha256"),
    ("states_npz", "states_npz", "states_npz_sha256"),
)


def _config_files(folder: Path, variant: str) -> dict[str, Path]:
    """The per-variant config, or the scene template when it has none."""
    path = _variant_path(folder, variant, "_config.json")
    if _is_file(path):
        return {"config_json": path}
    templates = sorted(folder.glob("*_config.json"))
    return {"scene_template_config": templates[0]} if templates else {}


def _exact_slots(folder: Path, variant: str) -> dict[str, Path]:
    """The per-variant files named exactly by the evidence convention."""
    found: dict[str, Path] = {}
    for role, suffix in _EXACT_SLOTS:
        path = _variant_path(folder, variant, suffix)
        if _is_file(path):
            found[role] = path
    return found


def _suffixed_slots(folder: Path, variant: str) -> dict[str, Path]:
    """The per-variant files the evidence convention recognises by suffix."""
    if not variant:
        return {}
    found: dict[str, Path] = {}
    for path in sorted(folder.glob(f"{variant}_*")):
        role = _suffix_role(path)
        if role is not None:
            found[role] = path
    return found


def _suffix_role(path: Path) -> str | None:
    """The role a file name suffix declares."""
    for suffix, role in _EVIDENCE_SUFFIXES:
        if path.name.endswith(suffix):
            return role
    return "variant_json" if _variant_document(path) else None


def _variant_document(path: Path) -> bool:
    """True for a JSON file that no exact slot or listed suffix claims."""
    if path.suffix != ".json":
        return False
    return not any(path.name.endswith(suffix) for suffix in _RESERVED_SUFFIXES)


def _spec_slots(folder: Path, variant: str) -> dict[str, Path]:
    """The documents a physical specification selects, digest verified."""
    spec = folder / "physical_spec.json"
    if not spec.is_file():
        return {}
    selected = _spec_selection(spec, variant)
    found: dict[str, Path] = {"spec_json": spec}
    for field, role, digest_field in _SPEC_SELECTIONS:
        chosen = _selected_file(folder, field, selected, digest_field)
        if chosen is not None:
            found[role] = chosen
    return found


def _spec_selection(spec: Path, variant: str) -> dict:
    """The file selection a physical specification makes for one variant."""
    source = json.loads(spec.read_text(encoding="utf8"))
    return source.get("variants", {}).get(variant, {})


def _selected_file(folder: Path, field: str, selected: dict,
                   digest_field: str) -> Path | None:
    """A file the specification selects, once its declared digest matches."""
    filename = selected.get(field)
    if not filename:
        return None
    candidate = folder / filename
    if not candidate.is_file():
        return None
    _require_digest(field, candidate, selected.get(digest_field))
    return candidate


def _require_digest(field: str, candidate: Path, digest) -> None:
    """Reject a selected file whose declared digest does not match it."""
    if not digest:
        return
    actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if actual != digest:
        raise ValueError(
            f"{field} checksum differs from the physical specification")


def _variant_path(folder: Path, variant: str, suffix: str) -> Path | None:
    """A per-variant file name, absent when the row states no variant."""
    return folder / f"{variant}{suffix}" if variant else None


def _is_file(path: Path | None) -> bool:
    """True when a path exists as a file."""
    return path is not None and path.is_file()
