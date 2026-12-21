"""Physical inputs to the native surface and impact envelope model."""

from dataclasses import dataclass
from math import sqrt
from zlib import crc32

import numpy as np

from ..core.constants import SR
from ..core.contact_law import reduced_modulus
from .native_batch import PbrJobKind, make_job


@dataclass(frozen=True)
class SurfacePath:
    """Opening position (m) and boundary slip speeds (m/s) in local axes."""

    shape: int
    material: object
    anchor: tuple
    before: tuple
    after: tuple

    def values(self):
        mat = self.material
        slope = sqrt(mat.mu_static**2 - mat.mu_dynamic**2)
        slope *= 1. - mat.porosity_fibrous
        return (mat.surface_roughness_m, slope, *self.anchor,
                *self.before, *self.after)


@dataclass(frozen=True)
class ContactPath:
    """A completed compressed interval, optionally including first impact."""

    samples: int
    world: int
    load_n: float
    radius_m: float
    a: SurfacePath
    b: SurfacePath
    onset_s: float = 0.
    duration_s: float = 0.

    def row(self):
        modulus = reduced_modulus(self.a.material, self.b.material)
        patch = np.cbrt(.75 * self.load_n * self.radius_m / modulus)
        indentation = patch**2 / self.radius_m
        return (self.onset_s * SR, self.duration_s * SR, patch,
                indentation, *self.a.values(), *self.b.values())

    def seeds(self, seed):
        def key(face):
            return crc32(f"{seed}:{self.world}:{face.shape}".encode())

        return key(self.a), key(self.b)


def _offsets(paths):
    lengths = np.asarray([p.samples for p in paths])
    if lengths.dtype.kind not in "iu" or np.any(lengths <= 0):
        raise ValueError("invalid reconstruction length")
    if sum(map(int, lengths)) > np.iinfo(np.int32).max:
        raise ValueError("too many samples for native reconstruction")
    return np.cumsum([0, *lengths], dtype=np.int32)


def profiles(batch, paths, seed):
    """Return nonnegative unit-mean contact envelopes in input order."""
    if not paths:
        return ()
    offsets = _offsets(paths)
    rows = np.asarray([p.row() for p in paths], dtype=float)
    if rows.shape != (len(paths), 26):
        raise ValueError("invalid contact path layout")
    seeds = np.array([p.seeds(seed) for p in paths], np.uint32)
    weights = np.empty(offsets[-1])
    job = make_job(
        PbrJobKind.RECONSTRUCTION, sample_rate=SR, rows=rows,
        offsets=offsets, seeds=seeds.view(np.int32), weights=weights,
        n_rows=len(paths), n_samples=len(weights))
    batch.run([job])
    return tuple(np.split(weights, offsets[1:-1]))
