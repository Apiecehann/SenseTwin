"""Channel compilation and sidecar pairing."""
from __future__ import annotations

import json
import math
import numpy as np
import os
import sys
from numbers import Real
from pathlib import Path
from pickle import UnpicklingError
from typing import Any
from zipfile import BadZipFile

from .evidence_index import _ADAPTER_CACHE
from .evidence_io import _cached, _close_adapter
from .evidence_paths import _contact_mechanisms_root


def compile_generic_channels(row: dict[str, Any], resources: dict[str, Any]) -> list[tuple[str, tuple[str, ...]]]:
    """Inspect generic scene channel kinds & material pairs with captions stripped (supports pre-resolved `scene_channels` for anonymized rows)."""
    if isinstance(row.get("scene_channels"), list):
        out: list[tuple[str, tuple[str, ...]]] = []
        for k, ms in row["scene_channels"]:
            if isinstance(ms, str):
                mats = (ms,) if ms else ()
            else:
                mats = tuple(str(m) for m in ms)
            out.append((str(k), mats))
        return out

    ws_env = os.environ.get("WORLDSONUS_ROOT")
    base = _contact_mechanisms_root()
    wa_root = Path(ws_env) if ws_env else ((base / "wave-a-work" / "repo") if base is not None else None)
    if wa_root is not None and wa_root.is_dir() and str(wa_root) not in sys.path:
        sys.path.insert(0, str(wa_root))
    try:
        from worldsonus.adapters.omnisense import OmniSenseAdapter

        key = (str(resources.get("canonical", ""))
               + "|" + str(resources.get("contacts", "")))
        adapter = _cached(
            _ADAPTER_CACHE, key, lambda: OmniSenseAdapter(resources),
            max_entries=4, on_evict=_close_adapter)
        raw_scene, _ = adapter.compile(dict(row))
        return [(str(c.kind.value), tuple(str(m) for m in c.materials)) for c in raw_scene.channels]
    except Exception:
        return []

def _resolve_sidecar_paths(contacts_root: Path, row: dict[str, Any], matches=None) -> tuple[Path, Path]:
    slug = str(row.get("id", "")).replace("/", "_")
    variant = str(row.get("evidence_variant") or row.get("variant") or "")
    driver = Path(str(row.get("driver") or ""))
    stem = driver.stem.removesuffix("_driver")
    def resolve(field, suffix):
        names = (stem+suffix, f"{slug}_{variant}"+suffix)
        candidates = ([Path(row[field])] if row.get(field) else []) + [
            base/name for base in (contacts_root, driver.parent) for name in names
            if base/name != driver]
        for path in dict.fromkeys(candidates):
            try:
                if path != driver and path.is_file() and (matches is None or matches(path, field)):
                    return path
            except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, BadZipFile, UnpicklingError, OverflowError):
                continue
        return contacts_root / (".missing" + suffix)
    return resolve("contact_npz_path", ".npz"), resolve("joint_npz_path", "_joint.npz")

def _sidecar_metadata(z):
    raw = z.get("metadata")
    meta = {}
    if raw is not None:
        data = raw.item()
        meta = json.loads(data) if isinstance(data, (str, bytes)) else data
        if not isinstance(meta, dict):
            raise ValueError("Invalid sidecar metadata")
        meta = dict(meta)
    for key in ("video_sha256", "source_sha256", "trace_sha256", "selected_state_sha256",
                "first_row", "fps", "frames", "unit", "radius_m"):
        if key in z:
            value = z[key].item()
            if key in meta and value != meta[key]:
                raise ValueError(f"Conflicting sidecar {key}")
            meta[key] = value
    return meta

def _matching_window(meta, times, duration, video_sha, source_sha, first_row=None, *, timestamped=False, render_duration=None):
    # Every identity declared by the driver must be corroborated by the sidecar.
    if video_sha and meta.get("video_sha256") != video_sha:
        return False
    parents = {meta.get(key) for key in ("source_sha256", "trace_sha256", "selected_state_sha256")}
    if source_sha and source_sha not in parents:
        return False
    frames = meta.get("frames", len(times))
    if not len(times) or not isinstance(frames, Real) or not float(frames).is_integer():
        return False
    if frames < len(times):
        return False
    if not timestamped and frames > len(times):
        # A dense prefix still identifies the full recording. Never extend its
        # last force/speed into a requested portion with no recorded packets.
        fps = meta.get("fps", 30.)
        if not fps or render_duration is None or render_duration > len(times)/fps + 1.e-6:
            return False
        if duration is not None and abs(duration - len(times)/fps) <= 1/fps + 1.e-5:
            # The driver itself may have been cut along with its sidecar.
            duration = frames/fps
    source_row = meta.get("first_row")
    if source_row is not None and (not isinstance(source_row, Real) or not float(source_row).is_integer() or source_row < 0):
        return False
    if first_row is not None and source_row != first_row:
        # A subset can identify either the parent window or its first source row.
        fps = meta.get("fps")
        if not (timestamped and fps and meta.get("first_row") is not None and
                abs((meta["first_row"]-first_row) - times[0]*fps) < 1.e-4):
            return False
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0.) or times[0] < 0.:
        return False
    if duration is None:
        return True
    if timestamped:
        # Explicit packet timestamps are relative to the selected source window.
        fps = meta.get("fps")
        if fps and len(times) == frames == round(duration*fps):
            # A full dense capture must agree with both ends of its clock.
            # Partial captures may start late or omit intermediate packets.
            tolerance = .5/fps + 1.e-6
            if times[0] > tolerance or abs(times[-1] - (frames-1)/fps) > tolerance:
                return False
        return times[-1] < duration + 1.e-6
    fps = float(meta.get("fps", 30.))
    return math.isfinite(fps) and fps > 0 and abs(frames/fps-duration) <= 1/fps + 1.e-5
