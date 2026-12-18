"""Independent, pair-identified continuous friction before a body sees it.

Tracks describe measured control-step descriptors. Their timestamps are aligned
explicitly; world geometry is never silently mixed with body-local geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .friction_tracks import (
    ContinuousFrictionSourceError,
    _NORMAL_TOLERANCE,
    _track,
    _validate_member_poses,
    _validate_quaternions,
)

_TANGENT_TOLERANCE = 1.0e-6
_ALIGNMENTS = frozenset({"control_step_end", "audio_sample"})


@dataclass(frozen=True)
class ContinuousFrictionSource:
    """One pair segment's tracks; tangential force acts on member_b."""

    source_id: str
    member_a: str
    port_a: str
    member_b: str
    port_b: str
    start_s: float
    end_s: float
    n_samples: int
    sample_times_s: np.ndarray
    normal: np.ndarray
    normal_load_n: np.ndarray
    slip_speed_m_s: np.ndarray
    power_w: np.ndarray
    material_a: str
    material_b: str
    segment_id: str
    provenance: str
    tangential_force_world_n: np.ndarray | None = None
    signed_traction_n: np.ndarray | None = None
    position_world_m: np.ndarray | None = None
    position_body_m: np.ndarray | None = None
    position_member: str = ""
    poses_xyzw: np.ndarray | None = None
    sample_alignment: str = "control_step_end"
    sample_rate_hz: float | None = None
    member_a_poses_xyzw: np.ndarray | None = None
    member_b_poses_xyzw: np.ndarray | None = None
    member_pose_frame: str = "world"

    rolling_power_w: np.ndarray | None = None
    spin_power_w: np.ndarray | None = None
    rolling_speed_rad_s: np.ndarray | None = None
    spin_speed_rad_s: np.ndarray | None = None
    time_origin_s: float = 0.0

    def __post_init__(self) -> None:
        _validate_identity(self)
        _validate_span(self)
        _validate_alignment(self)
        _validate_tracks(self)
        _validate_geometry(self)
        _validate_member_poses(self)
        _validate_force(self)
        _validate_motion(self)

    @property
    def pair(self) -> tuple[str, str]:
        """The ordered member pair this physical source belongs to."""
        return self.member_a, self.member_b


def validate_friction_sources(sources) -> tuple[ContinuousFrictionSource, ...]:
    """Validate a source collection and reject duplicate stable identities."""
    if not isinstance(sources, tuple):
        raise ContinuousFrictionSourceError(
            "friction_sources must be a tuple of continuous friction sources"
        )
    _check_source_types(sources)
    _check_unique_ids(sources)
    return sources


def _check_source_types(sources) -> None:
    for source in sources:
        if not isinstance(source, ContinuousFrictionSource):
            raise ContinuousFrictionSourceError(
                "friction_sources entries must be continuous friction sources"
            )


def _validate_identity(source: ContinuousFrictionSource) -> None:
    names = (
        "source_id", "member_a", "port_a", "member_b", "port_b",
        "material_a", "material_b", "segment_id", "provenance",
    )
    for name in names:
        _identifier(getattr(source, name), name)
    if source.member_a == source.member_b:
        raise ContinuousFrictionSourceError(
            "A friction source needs two distinct members"
        )


def _identifier(value, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContinuousFrictionSourceError(
            f"{name} must be a non-empty string"
        )


def _validate_span(source: ContinuousFrictionSource) -> None:
    _finite(source.start_s, "start_s")
    _finite(source.end_s, "end_s")
    if source.start_s < 0.0 or source.end_s <= source.start_s:
        raise ContinuousFrictionSourceError(
            "Friction span must satisfy 0 <= start_s < end_s"
        )
    if (isinstance(source.n_samples, bool)
            or not isinstance(source.n_samples, int) or source.n_samples <= 0):
        raise ContinuousFrictionSourceError(
            "n_samples must be a positive integer"
        )


def _validate_alignment(source: ContinuousFrictionSource) -> None:
    if source.sample_alignment not in _ALIGNMENTS:
        raise ContinuousFrictionSourceError(
            f"Unknown friction sample alignment {source.sample_alignment!r}"
        )
    _validate_sample_rate(source)


def _validate_sample_rate(source: ContinuousFrictionSource) -> None:
    if source.sample_rate_hz is None:
        _require_audio_rate(source.sample_alignment)
        return
    _finite(source.sample_rate_hz, "sample_rate_hz")
    if source.sample_rate_hz <= 0.0:
        raise ContinuousFrictionSourceError("sample_rate_hz must be positive")


def _require_audio_rate(alignment: str) -> None:
    if alignment == "audio_sample":
        raise ContinuousFrictionSourceError(
            "Audio-aligned tracks require sample_rate_hz"
        )


def _validate_tracks(source: ContinuousFrictionSource) -> None:
    times = _track(source, "sample_times_s", source.n_samples)
    _check_chronological(times)
    _track(source, "normal", source.n_samples, 3)
    _check_normal(source.normal)
    for name in ("normal_load_n", "slip_speed_m_s", "power_w"):
        values = _track(source, name, source.n_samples)
        if np.any(values < 0.0):
            raise ContinuousFrictionSourceError(f"{name} must be non-negative")


def _validate_motion(source):
    from .friction_motion import ANGULAR

    if all(getattr(source, name) is None for name in ANGULAR):
        return
    for name in ANGULAR:
        _nonnegative_track(source, name)
    _validate_total(source)


def _validate_total(source):
    total = source.rolling_power_w + source.spin_power_w
    if np.any(total > source.power_w + 1.e-12):
        raise ContinuousFrictionSourceError("Excess angular power")


def _nonnegative_track(source, name):
    if np.any(_track(source, name, source.n_samples) < 0.0):
        raise ContinuousFrictionSourceError(f"{name} must be non-negative")


def _check_chronological(times: np.ndarray) -> None:
    if np.any(np.diff(times) < 0.0):
        raise ContinuousFrictionSourceError(
            "Friction sample timestamps must be chronological"
        )


def _check_normal(normal: np.ndarray) -> None:
    norms = np.linalg.norm(normal, axis=1)
    if np.any(np.abs(norms - 1.0) > _NORMAL_TOLERANCE):
        raise ContinuousFrictionSourceError(
            "normal tracks must be unit vectors"
        )


def _validate_geometry(source: ContinuousFrictionSource) -> None:
    world = source.position_world_m is not None
    local = source.position_body_m is not None
    if world == local:
        raise ContinuousFrictionSourceError(
            "Friction geometry needs exactly one world or body-local track"
        )
    if world:
        _track(source, "position_world_m", source.n_samples, 3)
        _reject_local_pose_metadata(source)
        return
    _track(source, "position_body_m", source.n_samples, 3)
    _validate_local_frame(source)


def _reject_local_pose_metadata(source: ContinuousFrictionSource) -> None:
    if source.position_member or source.poses_xyzw is not None:
        raise ContinuousFrictionSourceError(
            "World geometry cannot carry body-local pose metadata"
        )


def _validate_local_frame(source: ContinuousFrictionSource) -> None:
    if source.position_member not in {source.member_a, source.member_b}:
        raise ContinuousFrictionSourceError(
            "Body-local geometry needs position_member_a or member_b"
        )
    poses = _track(source, "poses_xyzw", source.n_samples, 7)
    _validate_quaternions(
        poses, "Body-local pose quaternions must be unit vectors")


def _validate_force(source: ContinuousFrictionSource) -> None:
    vector = source.tangential_force_world_n is not None
    signed = source.signed_traction_n is not None
    if vector == signed:
        raise ContinuousFrictionSourceError(
            "Friction needs exactly one tangential force or signed "
            "traction track"
        )
    if vector:
        _tangent_track(source, "tangential_force_world_n")
        return
    _tangent_track(source, "signed_traction_n")


def _tangent_track(source: ContinuousFrictionSource, name: str) -> None:
    values = _track(source, name, source.n_samples, 3)
    dots = np.abs(np.sum(values * source.normal, axis=1))
    scale = np.maximum(1.0, np.linalg.norm(values, axis=1))
    if np.any(dots > _TANGENT_TOLERANCE * scale):
        raise ContinuousFrictionSourceError(
            f"{name} must be tangent to normal"
        )


def _check_unique_ids(sources: tuple[ContinuousFrictionSource, ...]) -> None:
    ids = [(source.source_id, source.segment_id) for source in sources]
    if len(ids) != len(set(ids)):
        raise ContinuousFrictionSourceError(
            "Friction source_id/segment_id pairs must be unique"
        )


def _finite(value, name: str) -> None:
    try:
        finite = math.isfinite(value)
    except TypeError as error:
        raise ContinuousFrictionSourceError(
            f"{name} must be finite"
        ) from error
    if not finite:
        raise ContinuousFrictionSourceError(f"{name} must be finite")
