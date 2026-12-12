"""Retarget assembled modal radiation with sample-aligned component poses."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .aperture_pose import PosedAperture, _require_projectable
from .listener import AssemblyRadiationSource, _distance

_QUATERNION_TOLERANCE = 1.0e-9


@dataclass(frozen=True)
class PosedRadiationSource:
    """An assembled source whose components follow rigid world poses.

    ``poses`` is one ``(sample, 7)`` track shared by every component, or one
    such track per component in ``base.apertures`` order. Each row contains
    ``position xyz`` followed by a unit ``quaternion xyzw``. Static evaluation
    uses sample zero. Track evaluation keeps the existing reduced modal
    contract: component poses are sampled through ``receiver_at`` at the
    aperture kernel's retarded evaluation times; no new modal retarded solver
    is introduced. Compact fallbacks retain their inverse-distance model.
    """

    base: AssemblyRadiationSource
    poses: object

    def __post_init__(self):
        _require_assembly(self.base)
        _validate_geometry(self.base)
        tracks = _pose_tracks(self.poses, len(self.base.apertures))
        object.__setattr__(self, "poses", tracks)

    @property
    def mode_count(self) -> int:
        return self.base.mode_count

    def gain(self, receiver) -> np.ndarray:
        """Complex pressure per modal velocity at the first component pose."""
        position = _position(receiver, "receiver")
        tracks = self.poses
        if not tracks or not len(tracks[0]):
            raise ValueError("static gain needs at least one component pose")
        out = np.zeros(self.mode_count, dtype=complex)
        for aperture, block, amplitude, anchor, pose in zip(
                self.base.apertures, self.base.blocks,
                self.base.fallback_amplitudes, self.base.anchors, tracks):
            out += _static_component(
                self.base, aperture, block, amplitude, anchor, position,
                pose[0])
        return out * self.base.scale

    def gain_track(self, receivers, receiver_at, sample_rate) -> np.ndarray:
        """Complex gains shaped ``(mode, sample)`` for one receiver track."""
        positions = _track_positions(receivers)
        out = np.zeros((self.mode_count, len(positions)), dtype=complex)
        if not len(positions):
            return out
        _track_sampler(receiver_at, sample_rate)
        for aperture, block, amplitude, anchor, pose in zip(
                self.base.apertures, self.base.blocks,
                self.base.fallback_amplitudes, self.base.anchors, self.poses):
            out += _track_component(
                self.base, aperture, block, amplitude, anchor, positions,
                receiver_at, sample_rate, pose)
        return out * self.base.scale[:, None]

    def with_scale(self, scale) -> "PosedRadiationSource":
        """Return a source with scalar or per-mode radiation scaling."""
        return replace(self, base=self.base.with_scale(scale))


def _static_component(base, aperture, block, amplitude, anchor, receiver,
                      pose):
    if aperture is None:
        return _static_fallback(base, block, amplitude, anchor, receiver,
                                pose)
    local = _local_receiver(receiver, pose)
    projected = base._project(aperture, local)
    return np.einsum("fc,cf->f", projected, block)


def _static_fallback(base, block, amplitude, anchor, receiver, pose):
    if not np.any(amplitude):
        return np.zeros(base.mode_count, dtype=complex)
    world = _world_point(_required_anchor(anchor), pose)
    return base._fallback_gain(receiver, block, amplitude, world)


def _track_component(base, aperture, block, amplitude, anchor, receivers,
                     receiver_at, sample_rate, pose):
    if len(pose) != len(receivers):
        raise ValueError("component pose tracks must align with receivers")
    if aperture is None:
        return _track_fallback(base, block, amplitude, anchor, receivers,
                               sample_rate, pose)
    local, local_at = _local_track(receivers, receiver_at, sample_rate, pose)
    projected = base._project_track(
        aperture, local, local_at, sample_rate)
    return np.einsum("fsc,cf->fs", projected, block)


def _track_fallback(base, block, amplitude, anchor, receivers, sample_rate,
                    pose):
    if not np.any(amplitude):
        return np.zeros((base.mode_count, len(receivers)), dtype=complex)
    local_anchor = _required_anchor(anchor)
    times = np.arange(len(receivers), dtype=float) / sample_rate
    positions, quaternions = _pose_at(pose, times, sample_rate)
    world = _world_anchor(local_anchor, positions, quaternions)
    distances = _distance(receivers, world)
    return (block.T @ amplitude)[:, None] / distances[None, :]


def _local_track(receivers, receiver_at, sample_rate, pose):
    def local_at(times):
        position, quaternion = _pose_at(pose, times, sample_rate)
        world = _positions(receiver_at(times), "receiver")
        return _rotate(world - position, quaternion, inverse=True)

    times = np.arange(len(receivers), dtype=float) / sample_rate
    return local_at(times), local_at


def _local_receiver(receiver, pose):
    return _rotate(receiver - pose[:3], pose[3:], inverse=True)


def _world_point(point, pose):
    return pose[:3] + _rotate(point, pose[3:])


def _world_anchor(point, positions, quaternions):
    return positions + _rotate(point, quaternions)


def _rotate(values, quaternions, inverse=False):
    vector = quaternions[..., :3]
    scalar = quaternions[..., 3:4]
    cross = np.cross(vector, values)
    sign = -1.0 if inverse else 1.0
    return values + 2.0 * sign * scalar * cross + 2.0 * np.cross(vector,
                                                               cross)


def _pose_at(track, times, sample_rate):
    if not len(track):
        raise ValueError("pose tracks need at least one sample")
    samples = np.asarray(times, dtype=float) * sample_rate
    position = np.stack([
        np.interp(samples, np.arange(len(track)), track[:, axis])
        for axis in range(3)
    ], axis=-1)
    return position, _slerp(track[:, 3:], samples)


def _slerp(quaternions, samples):
    if len(quaternions) == 1:
        return np.broadcast_to(
            quaternions[0], np.shape(samples) + (4,)).copy()
    indices = np.clip(
        np.searchsorted(np.arange(len(quaternions)), samples, side="right")
        - 1, 0, len(quaternions) - 2)
    starts, ends = quaternions[indices], quaternions[indices + 1]
    dots = np.sum(starts * ends, axis=-1, keepdims=True)
    signs = np.where(dots < 0.0, -1.0, 1.0)
    ends = ends * signs
    dots = np.clip(dots * signs, -1.0, 1.0)
    omega = np.arccos(dots)
    sine = np.sin(omega)
    linear = np.abs(sine) < 1.0e-12
    safe = np.where(linear, 1.0, sine)
    fraction = (samples - indices)[..., None]
    result = (np.sin((1.0 - fraction) * omega) * starts
              + np.sin(fraction * omega) * ends) / safe
    if np.any(linear):
        result = np.where(
            linear, (1.0 - fraction) * starts + fraction * ends, result)
    return result / np.linalg.norm(result, axis=-1, keepdims=True)


def _pose_tracks(poses, count):
    values = _pose_array(poses)
    if values is None:
        return _component_pose_tracks(poses, count)
    return _shaped_pose_tracks(values, poses, count)


def _pose_array(poses):
    try:
        return np.asarray(poses, dtype=float)
    except (TypeError, ValueError):
        return None


def _shaped_pose_tracks(values, poses, count):
    if values.ndim == 2:
        track = _pose_track(values)
        return (track,) * count
    if values.ndim == 3:
        return _component_pose_tracks(poses, count)
    raise ValueError("component poses must have shape (n_samples, 7)")


def _component_pose_tracks(poses, count):
    rows = tuple(poses)
    if len(rows) != count:
        raise ValueError("pose tracks must align with base.apertures")
    tracks = tuple(_pose_track(row) for row in rows)
    _require_aligned(tracks)
    return tracks


def _pose_track(values):
    out = np.array(values, dtype=float, copy=True)
    if out.ndim != 2 or out.shape[1] != 7:
        raise ValueError("component poses must have shape (n_samples, 7)")
    if not np.all(np.isfinite(out)):
        raise ValueError("component poses must be finite")
    _normalize_quaternions(out)
    out.setflags(write=False)
    return out


def _normalize_quaternions(poses):
    quaternions = poses[:, 3:]
    norms = np.linalg.norm(quaternions, axis=1)
    if np.any(np.abs(norms - 1.0) > _QUATERNION_TOLERANCE):
        raise ValueError("component quaternions must have unit norm")
    quaternions /= norms[:, None]


def _require_aligned(tracks):
    if len({len(track) for track in tracks}) > 1:
        raise ValueError("component pose tracks must have equal sample counts")


def _require_assembly(base):
    if not isinstance(base, AssemblyRadiationSource):
        raise ValueError("base must be an AssemblyRadiationSource")


def _validate_geometry(base):
    for aperture, anchor in zip(base.apertures, base.anchors):
        _require_aperture(aperture)
        if anchor is not None:
            _position(anchor, "fallback anchor")


def _require_aperture(aperture):
    if aperture is None:
        return
    if isinstance(aperture, PosedAperture):
        _require_aperture(aperture.base)
        return
    _require_projectable(aperture)


def _required_anchor(anchor):
    if anchor is None:
        raise ValueError("Spatial radiation needs a source anchor")
    return _position(anchor, "fallback anchor")


def _position(values, name):
    out = np.asarray(values, dtype=float)
    if out.shape != (3,) or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be a finite position triple")
    return out


def _positions(values, name):
    out = np.asarray(values, dtype=float)
    if out.ndim < 1 or out.shape[-1] != 3:
        raise ValueError(f"{name} must end in three coordinates")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite")
    return out


def _track_positions(receivers):
    out = np.asarray(receivers, dtype=float)
    if out.ndim != 2 or out.shape[1] != 3:
        raise ValueError("receivers must have shape (n_samples, 3)")
    if not np.all(np.isfinite(out)):
        raise ValueError("receivers must be finite")
    return out


def _track_sampler(receiver_at, sample_rate):
    if not callable(receiver_at):
        raise ValueError("receiver_at must be callable")
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("sample_rate must be finite and positive")
