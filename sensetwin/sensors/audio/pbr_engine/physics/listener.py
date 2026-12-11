"""Retargetable radiation sources attached to compiled modal banks."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class RadiationSource(Protocol):
    """A modal radiation projector at one or more listener poses."""

    mode_count: int

    def gain(self, receiver) -> np.ndarray:
        """Complex pressure per modal velocity at one world receiver."""

    def gain_track(self, receivers, receiver_at, sample_rate) -> np.ndarray:
        """Complex gains shaped ``(mode, sample)`` for one receiver track."""

    def with_scale(self, scale) -> "RadiationSource":
        """Return a source with scalar or per-mode radiation scaling."""


def _mode_scale(scale, count: int) -> np.ndarray:
    values = np.asarray(scale, dtype=float)
    if values.ndim == 0:
        values = np.full(count, float(values))
    _validate_scale(values, count)
    return values

def _validate_scale(values, count):
    if values.shape != (count,):
        raise ValueError("Radiation scale must be scalar or per-mode")
    if not np.all(np.isfinite(values)):
        raise ValueError("Radiation scale must be finite")


def _distance(positions, anchor) -> np.ndarray:
    distance = np.linalg.norm(np.asarray(positions) - anchor, axis=-1)
    if not np.all(np.isfinite(distance)) or np.any(distance <= 0.0):
        raise ValueError("A compact radiation receiver needs nonzero distance")
    return distance


@dataclass(frozen=True)
class BodyRadiationGroup:
    """One aperture shared by the listed body modes."""

    aperture: object
    indices: tuple[int, ...]
    frequencies: tuple[float, ...]
    masses: tuple[float, ...]
    canonicalize: bool = False


@dataclass(frozen=True)
class BodyRadiationSource:
    """Grouped body apertures with the compiler's mass scaling."""

    groups: tuple[BodyRadiationGroup, ...]
    mode_count: int
    scale: np.ndarray | float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "scale", _mode_scale(
            self.scale, self.mode_count))

    def _project(self, aperture, frequencies, receiver):
        from .radiation_track import project_aperture
        return project_aperture(aperture, frequencies, receiver)

    @cached_property
    def _diagonal_projection(self):
        from .radiation_diagonal import _ProjectionCache
        return _ProjectionCache(self.groups)

    def _project_track(self, aperture, frequencies, receivers,
                       receiver_at, sample_rate):
        return self._diagonal_projection.project(
            aperture, frequencies, receivers, receiver_at, sample_rate)

    def _values(self, group: BodyRadiationGroup, projected):
        shape = (-1,) + (1,) * (projected.ndim - 1)
        values = projected * np.sqrt(group.masses).reshape(shape)
        if group.canonicalize:
            values = 1j * np.conjugate(values)
        return values

    def _diagonal_values(self, group: BodyRadiationGroup, projected):
        values = projected * np.sqrt(group.masses)[:, None]
        if group.canonicalize:
            values = 1j * np.conjugate(values)
        return values

    def gain(self, receiver) -> np.ndarray:
        out = np.zeros(self.mode_count, dtype=complex)
        for group in self.groups:
            projected = self._project(
                group.aperture, group.frequencies, receiver)
            values = self._values(group, projected)
            out[list(group.indices)] = np.diagonal(values)
        return out * self.scale

    def gain_track(self, receivers, receiver_at, sample_rate) -> np.ndarray:
        receivers = np.asarray(receivers, dtype=float)
        out = np.zeros((self.mode_count, len(receivers)), dtype=complex)
        if not len(receivers):
            return out
        for group in self.groups:
            projected = self._project_track(
                group.aperture, group.frequencies, receivers,
                receiver_at, sample_rate)
            values = self._diagonal_values(group, projected)
            out[list(group.indices)] = values
        return out * self.scale[:, None]

    def with_scale(self, scale) -> "BodyRadiationSource":
        return replace(self, scale=self.scale * _mode_scale(
            scale, self.mode_count))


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

    def _validate_component(self, block, amplitude):
        size = np.shape(block)[0]
        if np.shape(block) != (size, self.mode_count):
            raise ValueError("Radiation mode blocks must align with bank")
        if np.shape(amplitude) != (size,):
            raise ValueError("Radiation fallback must align with block")

    def _project(self, aperture, receiver):
        from .radiation_track import project_aperture
        return project_aperture(aperture, self.frequencies, receiver)

    def _project_track(self, aperture, receivers, receiver_at, sample_rate):
        from .radiation_track import project_aperture_track
        return project_aperture_track(
            aperture, self.frequencies, receivers, receiver_at, sample_rate)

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
            local = self._project(aperture, receiver)
            out += np.einsum("fc,cf->f", local, block)
        return out * self.scale

    def gain_track(self, receivers, receiver_at, sample_rate) -> np.ndarray:
        receivers = np.asarray(receivers, dtype=float)
        out = np.zeros((self.mode_count, len(receivers)), dtype=complex)
        if len(receivers):
            self._accumulate_track(
                out, receivers, receiver_at, sample_rate)
        return out * self.scale[:, None]

    def _accumulate_track(self, out, receivers, receiver_at, sample_rate):
        for aperture, block, amplitude, anchor in zip(
                self.apertures, self.blocks,
                self.fallback_amplitudes, self.anchors):
            if aperture is None:
                out += self._fallback_track(
                    receivers, block, amplitude, anchor)
                continue
            local = self._project_track(
                aperture, receivers, receiver_at, sample_rate)
            out += np.einsum("fsc,cf->fs", local, block)

    def with_scale(self, scale) -> "AssemblyRadiationSource":
        return replace(self, scale=self.scale * _mode_scale(
            scale, self.mode_count))

def _require_fixed_fallback(positions):
    if np.any(positions != positions[0]):
        raise ValueError(
            "aperture-free fallback cannot provide moving-listener "
            "propagation delay")


@dataclass(frozen=True)
class CombinedRadiationSource:
    """Concatenated source blocks for banks built by concatenating modes."""

    sources: tuple[RadiationSource, ...]
    mode_count: int

    def __post_init__(self):
        if sum(source.mode_count for source in self.sources) != self.mode_count:
            raise ValueError("Combined radiation mode counts must align")

    def gain(self, receiver) -> np.ndarray:
        if not self.sources:
            return np.zeros(self.mode_count, dtype=complex)
        return np.concatenate([source.gain(receiver)
                               for source in self.sources])

    def gain_track(self, receivers, receiver_at, sample_rate) -> np.ndarray:
        if not self.sources:
            return np.zeros((self.mode_count, len(receivers)), dtype=complex)
        return np.concatenate([source.gain_track(
            receivers, receiver_at, sample_rate) for source in self.sources],
            axis=0)

    def with_scale(self, scale) -> "CombinedRadiationSource":
        values = _mode_scale(scale, self.mode_count)
        sources = []
        start = 0
        for source in self.sources:
            stop = start + source.mode_count
            sources.append(source.with_scale(values[start:stop]))
            start = stop
        return replace(self, sources=tuple(sources))


@dataclass(frozen=True)
class _SilentRadiationSource:
    """A missing source's modes, preserving concatenated bank ordering."""

    mode_count: int

    def gain(self, receiver) -> np.ndarray:
        return np.zeros(self.mode_count, dtype=complex)

    def gain_track(self, receivers, receiver_at, sample_rate) -> np.ndarray:
        return np.zeros((self.mode_count, len(receivers)), dtype=complex)

    def with_scale(self, scale) -> "_SilentRadiationSource":
        return self


def combine_radiation_sources(*sources: RadiationSource | None
                              ) -> CombinedRadiationSource | None:
    """Combine optional sources without changing their modal ordering."""
    if all(source is None for source in sources):
        return None
    present = tuple(_SilentRadiationSource(0) if source is None else source
                    for source in sources)
    return CombinedRadiationSource(
        present, sum(source.mode_count for source in present))
