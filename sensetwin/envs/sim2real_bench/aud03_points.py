"""Extract solved fill-to-shell point loads in one settled Bench world."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.audio.automatic_contact_points import POINT_VECTORS
from sensetwin.sensors.audio.automatic_contact_runtime_substeps import (
    _bind_sequence,
)
from sensetwin.sensors.audio.automatic_contact_solve import loaded_points
from sensetwin.sensors.audio.pbr_engine.render.particle_sources import (
    Bead, Parcel, require,
)

from .aud03_fill import FILLS
from .strict_recording import WIDTH


@dataclass(frozen=True)
class Inventory:
    labels: tuple
    owners: tuple

    def bind(self):
        bodies = [label.split("/")[-1] for label in self.labels]
        groups = np.zeros(len(bodies) + 1, dtype=int)
        for k, name in _fills():
            groups[_body(bodies, name)] = k
        for j in range(3):
            groups[_body(bodies, f"OpaqueTin_{j}")] = -1
        require(set(np.flatnonzero(groups)) <= set(self.owners),
                "missing A03 collision shapes")
        return groups

    def check(self, shapes, bodies):
        require(np.all((shapes >= 0) & (shapes < len(self.owners))),
                "unknown A03 shape")
        require(np.array_equal(np.asarray(self.owners)[shapes], bodies),
                "incorrect A03 shape owner")
        require(np.all((bodies >= -1) & (bodies < len(self.labels))),
                "unknown A03 body")


def _fills():
    for k, fill in enumerate(FILLS[1:], 1):
        for j in range(len(fill.offsets)):
            yield k, f"{fill.name}_{j}"


def _body(names, key):
    require(names.count(key) == 1, f"missing or ambiguous {key}")
    return names.index(key)


def bind(summary, frame, count):
    forces = summary.substep_forces
    require(forces is not None, "missing A03 solver points")
    require(not forces.overflowed, "A03 point buffer overflow")
    require("solve_sequence" in (forces.contact_points or {}),
            "missing A03 solve evidence")
    require(summary.last_sequence == count, "A03 substep gap")
    require(np.all(forces.arrays["sequence"] == count),
            "inconsistent pair sequence")
    batch = SimpleNamespace(
        time_s=summary.time_s, duration_s=1 / 30, sample_index=frame,
        capture_sequence=(frame + 1) * count, dropped_samples=0,
    )
    from dataclasses import replace
    arrays = dict(forces.arrays, sequence=forces.arrays["sequence"].copy())
    copy = replace(forces, arrays=arrays)
    return _bind_sequence(copy, batch, None, frame, count).contact_points


def _indices(model, groups, p):
    model.check(p["shape0"], p["body0"])
    model.check(p["shape1"], p["body1"])
    a = groups[p["body0"]]
    b = groups[p["body1"]]
    selected = np.flatnonzero((a * b < 0) & loaded_points(p))
    require(np.all(p["world"][selected] == 0), "foreign fill world")
    require(np.all(p["solve_sequence"][selected] > 0),
            "unverified A03 point solve")
    return selected


@dataclass(frozen=True)
class Point:
    sequence: int
    row: int
    shape0: int
    shape1: int
    duration: float
    end_sample: int
    vectors: tuple

    @property
    def identity(self):
        return f"{self.sequence}/{self.row}"

    def transfer(self, model, groups, grain_radius, loss):
        a = groups[model.owners[self.shape0]]
        b = groups[model.owners[self.shape1]]
        require(a * b < 0, "expected fill against shell")
        sign = 1 if a > 0 else -1
        _, n, f, t, v, w, post_v, post_w = np.asarray(self.vectors, float)
        normal = -sign * n / np.linalg.norm(n)
        impulse = sign * f * self.duration
        velocity = sign * (v + post_v) / 2
        args = (self.identity, normal, impulse, velocity, loss)
        if max(a, b) == 1:
            return Parcel(*args, grain_radius)
        return Bead(*args, FILLS[2].radius, sign * t * self.duration,
                    sign * (w + post_w) / 2)


def contacts(model, groups, p, frame):
    ids = _indices(model, groups, p)
    count = len(p["duration_s"])
    ticks = np.repeat(np.arange(count), p["point_count"])[ids]
    samples = ((ticks + 1) * WIDTH + count - 1) // count
    require(np.allclose(p["duration_s"], 1 / (30 * count),
                        rtol=1e-12, atol=0.), "uneven A03 clock")
    for i, step, sample in zip(ids, ticks, samples):
        vectors = tuple(tuple(p[k][i].tolist()) for k in POINT_VECTORS)
        yield Point(
            int(p["solve_sequence"][i]), int(p["solver_row"][i]),
            int(p["shape0"][i]), int(p["shape1"][i]),
            float(p["duration_s"][step]), frame * WIDTH + int(sample),
            vectors,
        )
