"""Continuous friction track validation and prefix-causal ZOH resampling."""
from __future__ import annotations

from dataclasses import replace
import math
from typing import TYPE_CHECKING

import numpy as np

from .constants import SR

if TYPE_CHECKING:
    from .friction_source import ContinuousFrictionSource

_NORMAL_TOLERANCE = 1.0e-6
_VECTOR_TRACKS = ("normal", "tangential_force_world_n", "signed_traction_n")
_SCALAR_TRACKS = ("normal_load_n", "slip_speed_m_s", "power_w")
_GEOMETRY_TRACKS = (
    "position_world_m", "position_body_m", "poses_xyzw",
    "member_a_poses_xyzw", "member_b_poses_xyzw",
)
_HELD_TRACKS = {
    "normal", "poses_xyzw", "member_a_poses_xyzw", "member_b_poses_xyzw",
}


class ContinuousFrictionSourceError(ValueError):
    """A friction source that cannot describe one physical contact pair."""


class FrictionCapabilityError(ValueError):
    """A requested friction source or representation is not available."""


def _track(source, name: str, n_samples: int, width: int | None = None):
    values = _array_values(source, name)
    _check_track_shape(values, name, n_samples, width)
    values.setflags(write=False)
    object.__setattr__(source, name, values)
    return values


def _array_values(source, name: str) -> np.ndarray:
    try:
        return np.array(getattr(source, name), dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise ContinuousFrictionSourceError(
            f"{name} must contain finite numbers"
        ) from error


def _check_track_shape(values, name, n_samples, width) -> None:
    shape = (n_samples,) if width is None else (n_samples, width)
    if values.shape != shape or not np.all(np.isfinite(values)):
        raise ContinuousFrictionSourceError(
            f"{name} must have finite shape {shape}"
        )


def _validate_quaternions(poses: np.ndarray, message: str) -> None:
    norms = np.linalg.norm(poses[:, 3:], axis=1)
    if np.any(np.abs(norms - 1.0) > _NORMAL_TOLERANCE):
        raise ContinuousFrictionSourceError(message)


def _validate_member_poses(source: ContinuousFrictionSource) -> None:
    _validate_member_pose_frame(source)
    _validate_member_pose_pair(source)


def _validate_member_pose_frame(source: ContinuousFrictionSource) -> None:
    if source.member_pose_frame not in {"world", "group"}:
        raise ContinuousFrictionSourceError(
            "member_pose_frame must be 'world' or 'group'"
        )


def _member_pose_names(source: ContinuousFrictionSource) -> tuple[str, ...]:
    names = ("member_a_poses_xyzw", "member_b_poses_xyzw")
    present = tuple(getattr(source, name) is not None for name in names)
    if present[0] != present[1]:
        raise ContinuousFrictionSourceError(
            "Member pose tracks must be provided together"
        )
    return names if present[0] else ()


def _validate_member_pose_pair(source: ContinuousFrictionSource) -> None:
    for name in _member_pose_names(source):
        poses = _track(source, name, source.n_samples, 7)
        _validate_quaternions(
            poses, "Member pose quaternions must be unit vectors")


def extract_friction_sources(sources, n_samples: int, sr: int = SR):
    """Resample an available source collection without lifecycle decisions."""
    from .friction_source import validate_friction_sources

    if sources is None:
        raise FrictionCapabilityError(
            "Continuous friction capability is missing"
        )
    try:
        available = tuple(sources)
    except TypeError as error:
        raise FrictionCapabilityError(
            "Continuous friction sources must be an iterable"
        ) from error
    validate_friction_sources(available)
    return tuple(resample_friction_source(source, n_samples, sr)
                 for source in available)


def resample_friction_source(
    source: ContinuousFrictionSource,
    n_samples: int,
    sr: int = SR,
) -> ContinuousFrictionSource:
    """ZOH one source to an audio prefix, zero outside its physical span."""
    _check_source(source)
    _check_request(n_samples, sr)
    query, indices, valid = _sample_query(source, 0, n_samples, sr)
    fields = _alignment_fields(n_samples, sr, query)
    fields.update(_resampled_tracks(source, indices, valid))
    return replace(source, **fields)


def resample_friction_source_active(source, n_samples: int, sr: int = SR):
    """ZOH powered or forced samples, or return ``(None, 0)`` for silence.

    Activity is local to the requested clip. A missing overlap or an overlap
    containing neither positive power nor nonzero traction sleeps before any
    graph planning; zero power with nonzero traction remains active.
    """
    _check_source(source)
    _check_request(n_samples, sr)
    query, indices, valid = _active_query(source, n_samples, sr)
    active = np.flatnonzero(_active_sample_mask(source, indices, valid,
                                               len(query)))
    if not len(active):
        return None, 0
    first, last = int(active[0]), int(active[-1]) + 1
    query = query[first:last]
    fields = _alignment_fields(len(query), sr, query)
    fields.update(_resampled_tracks(
        source, indices[first:last], valid[first:last]))
    return replace(source, **fields), int(round(query[0] * sr))


def _active_sample_mask(source, indices, valid, count: int) -> np.ndarray:
    selected = indices[valid]
    traction = _traction_track(source)[selected]
    forced = np.any(traction != 0.0, axis=1)
    active = np.zeros(count, dtype=bool)
    active[valid] = (source.power_w[selected] > 0.0) | forced
    return active


def _traction_track(source) -> np.ndarray:
    if source.tangential_force_world_n is not None:
        return source.tangential_force_world_n
    return source.signed_traction_n


def _active_query(source, n_samples: int, sr: int):
    first = max(0, int(np.floor(source.start_s * sr)) - 1)
    stop = min(n_samples, int(np.ceil(source.end_s * sr)) + 1)
    return _sample_query(source, first, stop, sr)


def _sample_query(source, first, stop, sr):
    ticks = np.arange(first, stop, dtype=np.float64)
    query = ticks / sr
    origin = source.time_origin_s
    times = query
    if origin and round(origin * sr) / sr == origin:
        # Match the subtraction used to localize measured timestamps.
        times = (ticks + round(origin * sr)) / sr - origin
    indices = np.searchsorted(source.sample_times_s, times, side="right") - 1
    valid = ((times >= source.start_s) & (times < source.end_s)
             & (indices >= 0))
    return query, indices, valid


def _check_source(source) -> None:
    from .friction_source import ContinuousFrictionSource

    if not isinstance(source, ContinuousFrictionSource):
        raise FrictionCapabilityError(
            f"Unknown continuous friction source {type(source).__name__}"
        )


def _alignment_fields(n_samples: int, sr: int, query):
    return {
        "n_samples": n_samples,
        "sample_times_s": query,
        "sample_alignment": "audio_sample",
        "sample_rate_hz": float(sr),
    }


def _resampled_tracks(source, indices, active):
    from .friction_motion import ANGULAR

    names = _VECTOR_TRACKS + _SCALAR_TRACKS + _GEOMETRY_TRACKS + ANGULAR
    fields = {}
    for name in names:
        values = _resample_track(source, name, indices, active)
        if values is not None:
            fields[name] = values
    return fields


def _check_request(n_samples: int, sr: int) -> None:
    _check_sample_count(n_samples)
    _check_sample_rate(sr)


def _check_sample_count(n_samples: int) -> None:
    if (isinstance(n_samples, bool) or not isinstance(n_samples, int)
            or n_samples <= 0):
        raise ValueError("n_samples must be a positive integer")


def _check_sample_rate(sr: int) -> None:
    if not math.isfinite(sr) or sr <= 0:
        raise ValueError("sr must be finite and positive")


def _resample_track(source, name: str, indices, active):
    values = getattr(source, name)
    if values is None:
        return None
    held = values[np.clip(indices, 0, len(values) - 1)].copy()
    if name not in _HELD_TRACKS:
        held[~active] = 0.0
    return held
