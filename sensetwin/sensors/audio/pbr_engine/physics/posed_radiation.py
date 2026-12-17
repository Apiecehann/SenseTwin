"""Retarget assembled modal radiation with sample-aligned component poses."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from .aperture_pose import PosedAperture, _require_projectable
from .listener import AssemblyRadiationSource
from .posed_radiation_geometry import (
    _component_span, _local_receiver, _position, _positions, _required_anchor,
    _track_component, _track_fallback, _world_anchor, _world_point,
)
from .posed_static_track import (
    fill_static_runs, fixed_component_track, fixed_track_plan,
)
from .posed_track import constant_pose, pose_tracks
from .radiation_cache import ComponentRadiationCache
from .radiation_track_wrappers import (
    batch_gain_component, execute_component_tasks,
)
from .radiation_track_device import (
    _UnsupportedDevice, require_device, supported_track_geometry,
)
from .radiation_utils import receiver_is_fixed as _fixed_receiver
from .radiation_warp import flush_nodes, node_batch


@dataclass(frozen=True)
class PosedRadiationSource:
    """An assembled source whose components follow rigid world poses.

    ``poses`` is one ``(sample, 7)`` track shared by every component, or one
    such track per component in ``base.apertures`` order. Each row contains
    ``position xyz`` followed by a unit ``quaternion xyzw``. Track evaluation
    samples each source component at candidate emission times and the receiver
    only at the current output time. The shared retarded solver evaluates the
    standard moving-receiver equation; compact fallbacks keep their existing
    inverse-distance model.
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

    @cached_property
    def _constant_gains(self) -> dict:
        """One exact-receiver assembled gain entry per constant component."""
        return {}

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

    @node_batch()
    def gain_track(self, receivers, receiver_at, sample_rate) -> np.ndarray:
        """Complex gains shaped ``(mode, sample)`` for one receiver track."""
        positions = _track_positions(receivers)
        out = np.zeros((self.mode_count, len(positions)), dtype=complex)
        if not len(positions):
            return out
        _track_sampler(receiver_at, sample_rate)
        fixed = _fixed_receiver(positions)
        parts, tasks, copies = [], [], []
        components = zip(
            self.base.apertures, self.base.blocks,
            self.base.fallback_amplitudes, self.base.anchors, self.poses)
        for index, (aperture, block, amplitude, anchor, pose) in enumerate(
                components):
            batched = self._batch_gain_component(
                index, aperture, block, amplitude, anchor, positions,
                receiver_at, sample_rate, pose, fixed)
            if batched is None:
                batched = (self._gain_component(
                    index, aperture, block, amplitude, anchor, positions,
                    receiver_at, sample_rate, pose, fixed), [], [])
            part, local_tasks, local_copies = batched
            parts.append(part)
            tasks.extend(local_tasks)
            copies.extend(local_copies)
        if tasks:
            execute_component_tasks(tasks)
        for source, target in copies:
            target[...] = source
        flush_nodes()
        for part in parts:
            out += part
        return out * self.base.scale[:, None]

    def _batch_gain_component(self, index, aperture, block, amplitude, anchor,
                              positions, receiver_at, sample_rate, pose,
                              fixed):
        return batch_gain_component(
            self, index, aperture, block, amplitude, anchor, positions,
            receiver_at, sample_rate, pose, fixed)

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
            gain = self._constant_gain(
                index, aperture, block, amplitude, anchor, positions[0], pose)
            return gain[:, None]
        if aperture is not None:
            return self._varying_fixed_component(
                index, aperture, block, amplitude, anchor, positions,
                receiver_at, sample_rate, pose)
        return _track_component(
            self.base, aperture, block, amplitude, anchor, positions,
            receiver_at, sample_rate, pose)

    def _constant_gain(self, index, aperture, block, amplitude, anchor,
                       receiver, pose):
        key = tuple(receiver)
        entry = self._constant_gains.get(index)
        if entry is not None and entry[0] == key:
            return entry[1]
        gain = _static_component(
            self.base, aperture, block, amplitude, anchor, receiver, pose[0],
            self.cache, self._component_key(index))
        self._constant_gains[index] = (key, gain)
        return gain

    def _varying_fixed_component(self, index, aperture, block, amplitude,
                                  anchor, positions, receiver_at, sample_rate,
                                  pose):
        effective = np.asarray(block, dtype=complex).T
        unique = not np.any(np.all(pose[1:] == pose[:-1], axis=1))
        cache = None if unique else self.cache

        def static(row):
            return _static_component(
                self.base, aperture, block, amplitude, anchor, positions[0],
                row, cache, self._component_key(index))

        runs, _safe, unsafe, _margin, reusable = fixed_track_plan(
            pose, positions[0], aperture, self.base.frequencies, sample_rate)
        out = np.zeros((block.shape[1], len(pose)), dtype=complex)
        geometry = self._compact_geometry(
            aperture, positions, receiver_at, sample_rate, pose, effective,
            unsafe)
        compact = self._compact_projection(
            aperture, block, amplitude, anchor, positions, receiver_at,
            sample_rate, pose, unsafe, geometry)
        if compact is not None:
            out[:, unsafe] = compact
            fill_static_runs(out, pose, static, runs, reusable)
            return out

        def track(start, stop):
            return _track_component(
                self.base, aperture, block, amplitude, anchor,
                positions, receiver_at, sample_rate, pose, (start, stop))

        return fixed_component_track(
            pose, positions, receiver_at, sample_rate, aperture,
            self.base.frequencies, static, track, block.shape[1])

    def _compact_geometry(self, aperture, positions, receiver_at, sample_rate,
                          pose, effective, unsafe):
        if not len(unsafe):
            return None
        return supported_track_geometry(
            aperture, self.base.frequencies, positions, receiver_at,
            sample_rate, pose, effective, sample_indices=unsafe)

    def _compact_projection(self, aperture, block, amplitude, anchor, positions,
                            receiver_at, sample_rate, pose, unsafe, geometry):
        if geometry is None:
            return None
        try:
            with require_device():
                return _track_component(
                    self.base, aperture, block, amplitude, anchor,
                    positions[unsafe], receiver_at, sample_rate, pose,
                    geometry=geometry)
        except _UnsupportedDevice:
            return None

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
    effective = np.asarray(block, dtype=complex).T
    if cache is not None:
        projected = cache.project(
            aperture, base.frequencies, local, component=component)
        return np.einsum("fc,cf->f", projected, block)
    return base._project(aperture, local, effective_modes=effective)


def _track_position_bounds(track):
    if not len(track):
        return None
    positions = track[:, :3]
    if not np.all(np.isfinite(positions)):
        return None
    return np.min(positions, axis=0), np.max(positions, axis=0)


def _static_fallback(base, block, amplitude, anchor, receiver, pose):
    if not np.any(amplitude):
        return np.zeros(base.mode_count, dtype=complex)
    world = _world_point(_required_anchor(anchor), pose)
    return base._fallback_gain(receiver, block, amplitude, world)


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
