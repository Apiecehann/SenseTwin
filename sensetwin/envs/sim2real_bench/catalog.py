"""Shared Twin26 identifiers and native task metadata. No simulator imports."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sensetwin.paths import CONFIGS_DIR

COLLECTION_SPLITS = ("train", "test")
TASKS_PATH = CONFIGS_DIR / "twin26" / "tasks_twin26.json"
REFERENCE_PATH = CONFIGS_DIR / "twin26" / "releases" / "Twin26-20261215-r1.json"

# Native prefix, short code prefix and CLI display name, in canonical track order.
TRACKS = {
    "geometric": ("3d", "D", "Geometric"),
    "tactile": ("tac", "T", "Tactile"),
    "acoustic": ("aud", "A", "Acoustic"),
    "omni": ("omni", "O", "Omni-Modal"),
}


def infer_track_from_task_id(task_id: str) -> str:
    tid = str(task_id).strip().lower()
    for track, (prefix, letter, _) in TRACKS.items():
        if tid.startswith(prefix + "_") or re.match(letter.lower() + r"[0-9]{2}(?:_|$)", tid):
            return track
    return "general"


def native_task_code(task_id: str) -> str:
    """Convert a native identifier to its slot. A slot alone does not imply physical equivalence."""
    track = infer_track_from_task_id(task_id)
    match = re.fullmatch(r"([a-z0-9]+)_([0-9]{2})_(.+)", task_id)
    if not match or track not in TRACKS or match[1] != TRACKS[track][0]:
        raise ValueError(f"Invalid native Twin26 task ID {task_id!r}")
    return TRACKS[track][1] + match[2]


def load_native_tasks(path: Path = TASKS_PATH) -> dict[str, dict[str, Any]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    codes = set()
    for track, entries in doc["tracks"].items():
        for entry in entries:
            tid, code = entry["task_id"], entry["code"]
            if tid in rows or code in codes:
                raise ValueError(f"Duplicate Twin26 task {code} / {tid}")
            if native_task_code(tid) != code or infer_track_from_task_id(tid) != track:
                raise ValueError(f"Invalid track or code for {track} / {code} / {tid}")
            codes.add(code)
            rows[tid] = entry
    if len(rows) != doc["total_tasks"]:
        raise ValueError("Twin26 task count differs from total_tasks")
    return rows


def catalog_with_references(reference_path: Path = REFERENCE_PATH) -> list[dict[str, Any]]:
    """Join by slot only for inspection. Training and collection use native IDs exclusively."""
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    by_code = {row["code"]: row for row in reference["tasks"]}
    native = load_native_tasks()
    if len(by_code) != len(reference["tasks"]) or set(by_code) != {row["code"] for row in native.values()}:
        raise ValueError("Reference and native catalogs must cover the same slots exactly once")
    result = []
    for tid, entry in native.items():
        ref = by_code[entry["code"]]
        if ref["legacy_key"] != tid:
            raise ValueError(f"Reference legacy key does not match {tid}")
        result.append({
            **entry,
            "track": infer_track_from_task_id(tid),
            "reference": {key: ref[key] for key in ("version", "name", "rig", "native_equivalence", "script")},
        })
    return result
