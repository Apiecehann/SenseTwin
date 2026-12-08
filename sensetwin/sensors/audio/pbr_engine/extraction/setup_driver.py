"""Driver clock alignment and sidecar matching."""
from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from .channels import (
    _matching_window,
    _resolve_sidecar_paths,
    _sidecar_metadata,
)
from .evidence_index import _lookup_source_json_by_sha


def _aligned_driver_channel(drv, t_d, name, clip_hi=None):
    """One non-negative driver meter resampled onto the audio clock."""
    if name not in drv.files:
        return np.zeros_like(t_d), False
    values = np.asarray(drv[name], dtype=np.float64)
    if values.shape != t_d.shape:
        raise ValueError(
            f"Driver channel {name!r} shape {values.shape} "
            f"does not match times {t_d.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Driver channel {name!r} contains non-finite values")
    out = np.maximum(values, 0.0)
    if clip_hi is not None:
        out = np.minimum(out, clip_hi)
    return out, True


def _driver_channels(ctx):
    """Sample the power, event-energy and brightness meters."""
    ctx.pw_d, ctx.has_pw_meter = _aligned_driver_channel(
        ctx.drv,
        ctx.t_d,
        "power_w",
    )
    ctx.ee_d, ctx.has_ee_meter = _aligned_driver_channel(
        ctx.drv,
        ctx.t_d,
        "event_energy_j",
    )
    ctx.br_d, ctx._ = _aligned_driver_channel(
        ctx.drv,
        ctx.t_d,
        "brightness",
        clip_hi=1.0,
    )


def _driver_identity(ctx):
    """Video and physical-source hashes, with the row as fallback."""
    if "video_sha256" in ctx.drv.files:
        ctx.vid_sha = str(ctx.drv["video_sha256"].item())
    else:
        ctx.vid_sha = str(ctx.row.get("video_sha256") or "")
    if "physical_source_sha256" in ctx.drv.files:
        ctx.src_sha = str(ctx.drv["physical_source_sha256"].item())
    else:
        ctx.src_sha = str(ctx.row.get("source_sha256") or "")


def _driver_extra_meta(ctx):
    """Merged free-form driver metadata, driver first and row last."""
    ctx.drv_extra_meta: dict[str, Any] = {}
    for key in ("extra_meta_json", "extra_metadata_json"):
        if key not in ctx.drv.files:
            continue
        try:
            parsed = json.loads(str(ctx.drv[key].item()))
        except Exception:
            continue
        if isinstance(parsed, dict):
            ctx.drv_extra_meta.update(parsed)
    if isinstance(ctx.row.get("extra_meta"), dict):
        ctx.drv_extra_meta.update(ctx.row["extra_meta"])


def _source_config(ctx):
    """Adopt the sibling config evidence declared by a resolved source."""
    if "config_json" in ctx.ev_files:
        return
    if not isinstance(ctx.src_json_doc, dict):
        return
    resolved = ctx.src_json_doc.get("_resolved_path")
    if not resolved:
        return
    source = Path(str(resolved))
    stem = source.stem.split("_")[0]
    candidates = [
        source.parent / f"{stem}_config.json",
        source.parent / "evidence" / f"{source.stem}_config.json",
    ]
    for candidate in candidates:
        if ctx.ev_variant and candidate.name.split("_")[0] != ctx.ev_variant:
            continue
        if candidate.is_file():
            ctx.ev_files["config_json"] = candidate
            break


def _install_finite_num(ctx):
    """Install the shared finite-number coercion used by every branch."""

    def finite(value):
        if isinstance(value, bool) or not isinstance(value, Real):
            return None
        if math.isfinite(value):
            return float(value)
        return None

    ctx._finite_num = finite


def _install_sidecar_times(ctx):
    """Install sidecar capture times, uniform when only an fps is stored."""

    def sidecar_times(side, n_len, default_fps, label):
        if "times" in side.files:
            times = np.asarray(side["times"], dtype=np.float64)
            invalid = times.ndim != 1 or len(times) != n_len
            invalid = invalid or not np.all(np.isfinite(times))
            if invalid:
                raise ValueError(
                    f"{label} sidecar 'times' must be 1D, "
                    "finite, and match signal length"
                )
            if n_len >= 2 and np.any(np.diff(times) <= 0.0):
                raise ValueError(
                    f"{label} sidecar 'times' must be strictly increasing"
                )
            return times
        fps = float(_sidecar_metadata(side).get("fps", default_fps))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid {label} capture cadence")
        return np.arange(n_len, dtype=np.float64) / fps

    ctx._sidecar_times = sidecar_times


def _first_row(ctx):
    """Recorded first row, cross-checked against the shared window."""
    if "first_row" in ctx.drv:
        first = ctx.drv["first_row"].item()
    else:
        first = ctx.row.get("first_row")
    window_path = ctx.ev_files.get("recording_window")
    if first is not None or not window_path:
        return first
    window = json.loads(window_path.read_text(encoding="utf8"))
    shas = {
        window.get("source_sha256"),
        window.get("trace_sha256"),
        window.get("selected_state_sha256"),
    }
    if ctx.vid_sha and ctx.vid_sha == window.get("video_sha256"):
        if ctx.src_sha in shas:
            first = window.get("first_row", first)
        first = window.get("first_row", first)
    return first


def _sidecar_meta_valid(meta):
    if not isinstance(meta.get("description", {}), dict):
        return False
    geometry = meta.get("description", {}).get("geometry", {})
    if not isinstance(geometry, dict):
        return False
    if "fps" in meta:
        meta["fps"] = float(meta["fps"])
        if not math.isfinite(meta["fps"]) or meta["fps"] <= 0.0:
            return False
    return True


def _sidecar_channels(side, signal):
    if signal == "signed_velocity":
        required = [signal]
    else:
        required = [signal, "slip_speed_m_s"]
    optional = (
        "signed_slip_velocity_m_s",
        "traversal_speed_m_s",
        "rotational_surface_speed_m_s",
        "joint_position_m",
        "joint_position",
        "recorded_torque_nm",
        "torque_nm",
        "angular_speed_rad_s",
    )
    extra = [
        key
        for key in side.files
        if key in optional or key.endswith("_load_n") or key == "clamp_force_n"
    ]
    return required + extra


def _sidecar_values_valid(side, channels, size):
    for name in set(channels):
        data = np.asarray(side[name], dtype=float)
        if data.shape != (size,) or not np.isfinite(data).all():
            return False
    return True


def _sidecar_units_valid(meta, signal):
    if signal != "signed_velocity":
        return True
    if meta.get("unit", "m/s") not in {"rad/s", "m/s"}:
        return False
    radius = meta.get("radius_m")
    if radius is None:
        return True
    return (
        isinstance(radius, Real)
        and math.isfinite(radius)
        and radius > 0
    )


def _sidecar_matches(ctx, path, field, drv_duration, first_row):
    """Whether one sidecar is the aligned trace for this scene."""
    with np.load(path, allow_pickle=True) as side:
        if field == "joint_npz_path":
            signal = "signed_velocity"
        else:
            signal = "support_load_n"
        if signal not in side:
            return False
        meta = _sidecar_metadata(side)
        if not _sidecar_meta_valid(meta):
            return False
        channels = _sidecar_channels(side, signal)
        size = len(side[signal])
        if not _sidecar_values_valid(side, channels, size):
            return False
        if not _sidecar_units_valid(meta, signal):
            return False
        default_fps = 30.0 if signal == "signed_velocity" else 60.0
        times = ctx._sidecar_times(side, size, default_fps, signal)
        if "times" not in side:
            meta.setdefault("fps", default_fps)
        duration = drv_duration or ctx.row.get("duration_s")
        return _matching_window(
            meta,
            times,
            duration,
            ctx.vid_sha,
            ctx.src_sha,
            first_row,
            timestamped="times" in side,
            render_duration=ctx.duration_s,
        )


def _stage_driver(ctx):
    """Align driver meters onto the audio clock."""
    _driver_channels(ctx)
    _driver_identity(ctx)
    _driver_extra_meta(ctx)
    ctx.src_json_doc = _lookup_source_json_by_sha(
        ctx.canonical_root,
        ctx.src_sha,
    )
    _source_config(ctx)
    drv_duration = None
    if "duration_s" in ctx.drv:
        drv_duration = float(ctx.drv["duration_s"].item())
    _install_finite_num(ctx)
    _install_sidecar_times(ctx)
    first_row = _first_row(ctx)

    def matches(path, field):
        return _sidecar_matches(ctx, path, field, drv_duration, first_row)

    ctx.contact_npz_path, ctx.joint_npz_path = _resolve_sidecar_paths(
        ctx.contacts_root,
        ctx.row,
        matches,
    )
    if not ctx.ch_kinds and ctx.joint_npz_path.is_file():
        ctx.ch_kinds = ["joint"]
