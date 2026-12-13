"""Coherent component radiation assembled onto a modal bank."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .radiation_utils import distance as _distance
from .radiation_utils import mode_scale as _mode_scale


@dataclass(frozen=True)
class AssemblyRadiationSource:
    """Component apertures and compact fallbacks projected onto bank modes.

    Live coordinate projections are coherently summed through their assembled
    mode blocks. A component without an aperture retains its one-metre
    resistance-derived amplitude and scales it by inverse distance from its
    stated physical anchor.
    """

    apertures: tuple[object | None, ...]
    offsets: object
    blocks: tuple[np.ndarray, ...]
    frequencies: np.ndarray
    fallback_amplitudes: tuple[np.ndarray, ...]
    anchors: tuple[object | None, ...]
    mode_count: int
    scale: np.ndarray | float = 1.0
    component_keys: tuple[object | None, ...] = ()

    def __post_init__(self):
        self._validate()
        object.__setattr__(self, "frequencies", np.asarray(
            self.frequencies, dtype=float))
        object.__setattr__(self, "scale", _mode_scale(
            self.scale, self.mode_count))

    def _validate(self):
        count = len(self.apertures)
        if any(len(values) != count for values in (
                self.blocks, self.fallback_amplitudes, self.anchors)):
            raise ValueError("Radiation component records must align")
        for block, amplitude in zip(self.blocks, self.fallback_amplitudes):
            self._validate_component(block, amplitude)
        self._validate_keys(count)

    def _validate_keys(self, count):
        if self.component_keys and len(self.component_keys) != count:
            raise ValueError("Radiation component keys must align")

    def _validate_component(self, block, amplitude):
        size = np.shape(block)[0]
        if np.shape(block) != (size, self.mode_count):
            raise ValueError("Radiation mode blocks must align with bank")
        if np.shape(amplitude) != (size,):
            raise ValueError("Radiation fallback must align with block")

    def _project(self, aperture, receiver, *, effective_modes=None):
        from .radiation_track import project_aperture
        return project_aperture(
            aperture, self.frequencies, receiver,
            effective_modes=effective_modes)

    def _project_track(self, aperture, receivers, receiver_at, sample_rate,
                       *, track_geometry=None, effective_modes=None):
        from .radiation_track import project_aperture_track
        return project_aperture_track(
            aperture, self.frequencies, receivers, receiver_at, sample_rate,
            track_geometry=track_geometry, effective_modes=effective_modes)

    def _fallback_gain(self, receiver, block, amplitude, anchor):
        if not np.any(amplitude):
            return np.zeros(self.mode_count, dtype=complex)
        if anchor is None:
            raise ValueError("Spatial radiation needs a source anchor")
        distance = _distance(receiver, np.asarray(anchor))
        return (block.T @ amplitude) / distance

    def _fallback_track(self, positions, block, amplitude, anchor):
        if not np.any(amplitude):
            return np.zeros((self.mode_count, len(positions)), dtype=complex)
        if anchor is None:
            raise ValueError("Spatial radiation needs a source anchor")
        _require_fixed_fallback(positions)
        distances = _distance(positions, np.asarray(anchor))
        return (block.T @ amplitude)[:, None] / distances[None, :]

    def gain(self, receiver) -> np.ndarray:
        out = np.zeros(self.mode_count, dtype=complex)
        for aperture, block, amplitude, anchor in zip(
                self.apertures, self.blocks,
                self.fallback_amplitudes, self.anchors):
            if aperture is None:
                out += self._fallback_gain(receiver, block, amplitude, anchor)
                continue
            effective = np.asarray(block, dtype=complex).T
            out += self._project(
                aperture, receiver, effective_modes=effective)
        return out * self.scale

    def gain_track(self, receivers, receiver_at, sample_rate) -> np.ndarray:
        receivers = np.asarray(receivers, dtype=float)
        out = np.zeros((self.mode_count, len(receivers)), dtype=complex)
        if len(receivers):
            fixed = self._fixed_track_gain(
                receivers, receiver_at, sample_rate)
            if fixed is not None:
                return np.broadcast_to(
                    fixed[:, None], out.shape).copy()
            self._accumulate_track(
                out, receivers, receiver_at, sample_rate)
        return out * self.scale[:, None]

    def _fixed_track_gain(self, receivers, receiver_at, sample_rate):
        if not np.all(receivers == receivers[0]):
            return None
        if not self._fixed_receiver_samples(receivers, receiver_at,
                                            sample_rate):
            return None
        return self.gain(receivers[0])

    def _fixed_receiver_samples(self, receivers, receiver_at, sample_rate):
        if not any(aperture is not None for aperture in self.apertures):
            return False
        from .radiation_track import _track_sampler
        _track_sampler(receiver_at, sample_rate)
        times = np.arange(len(receivers), dtype=float) / sample_rate
        sampled = np.asarray(receiver_at(times), dtype=float)
        return np.array_equal(sampled, receivers)

    def _accumulate_track(self, out, receivers, receiver_at, sample_rate):
        for aperture, block, amplitude, anchor in zip(
                self.apertures, self.blocks,
                self.fallback_amplitudes, self.anchors):
            if aperture is None:
                out += self._fallback_track(
                    receivers, block, amplitude, anchor)
                continue
            effective = np.asarray(block, dtype=complex).T
            out += self._project_track(
                aperture, receivers, receiver_at, sample_rate,
                effective_modes=effective)

    def with_scale(self, scale) -> "AssemblyRadiationSource":
        return replace(self, scale=self.scale * _mode_scale(
            scale, self.mode_count))


def _require_fixed_fallback(positions):
    if np.any(positions != positions[0]):
        raise ValueError(
            "aperture-free fallback cannot provide moving-listener "
            "propagation delay")
