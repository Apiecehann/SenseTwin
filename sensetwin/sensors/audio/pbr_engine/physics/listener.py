"""Retargetable radiation sources attached to compiled modal banks."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Protocol, runtime_checkable

import numpy as np


def __getattr__(name):
    """Lazily preserve the historical radiation-source re-exports."""
    if name == "AssemblyRadiationSource":
        from .assembly_radiation_source import AssemblyRadiationSource
        return AssemblyRadiationSource
    if name == "_distance":
        from .radiation_utils import distance
        return distance
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
        from .radiation_utils import mode_scale
        object.__setattr__(self, "scale", mode_scale(
            self.scale, self.mode_count))

    def _project(self, aperture, frequencies, receiver):
        from .radiation_track import project_aperture
        return project_aperture(aperture, frequencies, receiver)

    @cached_property
    def _diagonal_projection(self):
        from .radiation_diagonal import _ProjectionCache
        return _ProjectionCache(self.groups)

    def clear_cache(self):
        """Release source-owned prepared surfaces; idempotent."""
        cache = self.__dict__.get("_diagonal_projection")
        if cache is not None:
            cache.clear()
            del self.__dict__["_diagonal_projection"]

    def _project_track(self, aperture, frequencies, receivers,
                       receiver_at, sample_rate, *, track_geometry=None):
        if track_geometry is not None:
            from .radiation_track import project_aperture_track
            return project_aperture_track(
                aperture, frequencies, receivers, receiver_at, sample_rate,
                track_geometry=track_geometry)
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
        from .radiation_utils import mode_scale
        return replace(self, scale=self.scale * mode_scale(
            scale, self.mode_count))


@dataclass(frozen=True)
class CombinedRadiationSource:
    """Concatenated source blocks for banks built by concatenating modes."""

    sources: tuple[RadiationSource, ...]
    mode_count: int

    def __post_init__(self):
        count = sum(source.mode_count for source in self.sources)
        if count != self.mode_count:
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
        from .radiation_utils import mode_scale
        values = mode_scale(scale, self.mode_count)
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
