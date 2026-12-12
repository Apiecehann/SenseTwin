"""Retarget assembled modal radiation with sample-aligned component poses."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from .aperture_pose import PosedAperture, _require_projectable
from .listener import AssemblyRadiationSource, _distance
from .posed_static_track import fixed_component_track
from .posed_track import constant_pose, pose_at, pose_tracks
from .radiation_cache import ComponentRadiationCache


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
    cache: ComponentRadiationCache | None = None

    def __post_init__(self):
        _require_assembly(self.base)
        _validate_geometry(self.base)
        tracks = pose_tracks(self.poses, len(self.base.apertures))
        object.__setattr__(self, "poses", tracks)

    @property
    def mode_count(self) -> int:
        return self.base.mode_count

    @cached_property
    def constant_poses(self) -> tuple[bool, ...]:
        """Cache exact fixed-pose flags for every immutable component track."""
        return tuple(constant_pose(track) for track in self.poses)

    @cached_property
    def position_bounds(self) -> tuple:
        """Vectorized world-position bounds for each immutable component."""
        return tuple(_track_position_bounds(track) for track in self.poses)

    def gain(self, receiver) -> np.ndarray:
        """Complex pressure per modal velocity at the first component pose."""
        position = _position(receiver, "receiver")
        tracks = self.poses
        if not tracks or not len(tracks[0]):
            raise ValueError("static gain needs at least one component pose")
        out = np.zeros(self.mode_count, dtype=complex)
        for index, (aperture, block, amplitude, anchor, pose) in enumerate(zip(
                self.base.apertures, self.base.blocks,
                self.base.fallback_amplitudes, self.base.anchors, tracks)):
            out += _static_component(
                self.base, aperture, block, amplitude, anchor, position,
                pose[0], self.cache, self._component_key(index))
        return out * self.base.scale

    def gain_track(self, receivers, receiver_at, sample_rate) -> np.ndarray:
        """Complex gains shaped ``(mode, sample)`` for one receiver track."""
        positions = _track_positions(receivers)
        out = np.zeros((self.mode_count, len(positions)), dtype=complex)
        if not len(positions):
            return out
        _track_sampler(receiver_at, sample_rate)
        fixed = _fixed_receiver(positions)
        for index, (aperture, block, amplitude, anchor, pose) in enumerate(zip(
                self.base.apertures, self.base.blocks,
                self.base.fallback_amplitudes, self.base.anchors, self.poses)):
            out += self._gain_component(
                index, aperture, block, amplitude, anchor, positions,
                receiver_at, sample_rate, pose, fixed)
        return out * self.base.scale[:, None]

    def _gain_component(self, index, aperture, block, amplitude, anchor,
                        positions, receiver_at, sample_rate, pose, fixed):
        if len(pose) != len(positions):
            raise ValueError("component pose tracks must align with receivers")
        if fixed:
            return self._fixed_gain_component(
                index, aperture, block, amplitude, anchor, positions,
                receiver_at, sample_rate, pose)
        return _track_component(
            self.base, aperture, block, amplitude, anchor, positions,
            receiver_at, sample_rate, pose)

    def _fixed_gain_component(self, index, aperture, block, amplitude, anchor,
                              positions, receiver_at, sample_rate, pose):
        if self.constant_poses[index]:
            return _static_component(
                self.base, aperture, block, amplitude, anchor,
                positions[0], pose[0], self.cache,
                self._component_key(index))[:, None]
        if aperture is not None:
            return self._varying_fixed_component(
                index, aperture, block, amplitude, anchor, positions,
                receiver_at, sample_rate, pose)
        return _track_component(
            self.base, aperture, block, amplitude, anchor, positions,
            receiver_at, sample_rate, pose)

    def _varying_fixed_component(self, index, aperture, block, amplitude,
                                 anchor, positions, receiver_at, sample_rate,
                                 pose):
        def static(row):
            return _static_component(
                self.base, aperture, block, amplitude, anchor, positions[0],
                row, self.cache, self._component_key(index))

        def track(start, stop):
            return _track_component(
                self.base, aperture, block, amplitude, anchor,
                positions[start:stop], receiver_at, sample_rate,
                pose[start:stop])

        return fixed_component_track(
            pose, positions, receiver_at, sample_rate, aperture,
            self.base.frequencies, static, track, block.shape[1])

    def _component_key(self, index):
        if not self.base.component_keys:
            return None
        return self.base.component_keys[index]

    def with_scale(self, scale) -> "PosedRadiationSource":
        """Return a source with scalar or per-mode radiation scaling."""
        return replace(self, base=self.base.with_scale(scale))


def _static_component(base, aperture, block, amplitude, anchor, receiver,
                      pose, cache=None, component=None):
    if aperture is None:
        return _static_fallback(base, block, amplitude, anchor, receiver,
                                pose)
    local = _local_receiver(receiver, pose)
    projected = (base._project(aperture, local) if cache is None else
                 cache.project(aperture, base.frequencies, local,
                               component=component))
    return np.einsum("fc,cf->f", projected, block)


def _track_position_bounds(track):
    if not len(track):
        return None
    positions = track[:, :3]
    if not np.all(np.isfinite(positions)):
        return None
    return np.min(positions, axis=0), np.max(positions, axis=0)


def _fixed_receiver(positions) -> bool:
    return bool(np.all(positions == positions[0]))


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
    positions, quaternions = pose_at(pose, times, sample_rate)
    world = _world_anchor(local_anchor, positions, quaternions)
    distances = _distance(receivers, world)
    return (block.T @ amplitude)[:, None] / distances[None, :]


def _local_track(receivers, receiver_at, sample_rate, pose):
    def local_at(times):
        position, quaternion = pose_at(pose, times, sample_rate)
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
