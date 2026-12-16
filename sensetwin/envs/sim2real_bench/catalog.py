"""Shared Twin26 identifiers and native task metadata. No simulator imports."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sensetwin.paths import CONFIGS_DIR

COLLECTION_SPLITS = ("train", "test")
TASKS_PATH = CONFIGS_DIR / "twin26" / "tasks_twin26.json"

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


def load_native_tasks(path: Path = TASKS_PATH) -> dict[str, dict[str, Any]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    codes = set()
    for track, entries in doc["tracks"].items():
        for entry in entries:
            tid, code = entry["task_id"], entry["code"]
            if tid in rows or code in codes:
                raise ValueError(f"Duplicate Twin26 task {code} / {tid}")
            prefix, letter, _ = TRACKS[track]
            if not tid.startswith(f"{prefix}_{code[1:]}_") or not code.startswith(letter):
                raise ValueError(f"Invalid track or code for {track} / {code} / {tid}")
            codes.add(code)
            rows[tid] = entry
    expected = {f"{prefix}{i:02d}" for prefix in "DTAO" for i in range(1, 9 if prefix in "DT" else 6)}
    if codes != expected or len(rows) != doc["total_tasks"] or doc["schema_version"] != "twin26.tasks.v2":
        raise ValueError("Twin26 task count differs from total_tasks")
    return rows


def native_task_code(task_id: str) -> str:
    """Require the current full ID. A shared track and number never identify a version."""
    try:
        return load_native_tasks()[task_id]["code"]
    except KeyError:
        raise ValueError(f"Unknown current Twin26 task ID {task_id!r}") from None


def catalog_with_references() -> list[dict[str, Any]]:
    return [dict(entry, track=infer_track_from_task_id(tid)) for tid, entry in load_native_tasks().items()]
