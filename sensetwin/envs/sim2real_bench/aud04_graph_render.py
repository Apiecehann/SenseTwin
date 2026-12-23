"""Bind solved Bench increments to local traces of the A04 graph."""

from collections import defaultdict
from copy import copy
from math import ceil

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.native_numeric import _load
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    pressure_samples,
)
from sensetwin.sensors.audio.pbr_engine.render.solved_modal import (
    PointLoad, SolvedReceiver, SourceBalance, SurfaceTrace,
)
from sensetwin.sensors.audio.pbr_engine.render.surface_field import (
    ContactPath, profiles,
)

from .aud04_graph import compile_scene
from .audio_solver import specimen
from .collector_audio_scene import MIC
from .collector_audio_surface import _advance


def _piece(name, anchor):
    if name != "heel" or anchor[0] <= .110:
        return name
    return "left" if anchor[1] >= 0 else "right"


def _trace(assembly, owner):
    prefix = owner + ".face"
    refs = [r for r in assembly.port_rows if r.startswith(prefix)]
    return SurfaceTrace(assembly, refs)


def _local(name, anchor):
    x, y, z = anchor
    if name == "heel":
        return x - .104, y, z
    if name in ("left", "right"):
        return x - .127, y - np.copysign(.024, y), z
    return anchor


def _map(traces, ref, face, orientation):
    anchor = face["anchor"]
    piece = _piece(ref.rsplit(".", 1)[0], anchor)
    return traces[piece].at(_local(piece, anchor), orientation)


def _relative(traces, edge, point):
    refs = edge.first, edge.second
    if point["reverse"]:
        refs = refs[::-1]
    inputs = zip(refs, point["faces"], point["rotations"], strict=True)
    a, b = (_map(traces, *side) for side in inputs)
    return a - b


def _count(point):
    return max(1, ceil((point["dt_s"] - point["delay_s"]) * SR - 1e-9))


def _path(pair, point):
    skip = point["delay_s"] * SR
    size = point["dt_s"] * SR
    a, b = (_advance(face, skip, size) for face in point["faces"])
    return ContactPath(_count(point), point["world"], point["load"],
                       specimen(pair).radius_m, a, b)


def _strikes(rows):
    for row in rows:
        delay = min(p["delay_s"] for p in row.surfaces)
        for point in row.surfaces:
            normal = np.asarray(point["normal"])
            force = -point["load"] * normal
            count = _count(point)
            pulse = np.full(count, point["dt_s"] * SR / count)
            yield row.pair_id, row.time_s - delay, point, force, pulse


def _sliding(batch, rows, seed):
    records = [(r, p) for r in rows for p in r.surfaces]
    paths = [_path(row.pair_id, p) for row, p in records]
    weights = profiles(batch, paths, seed)
    for (row, point), field in zip(records, weights, strict=True):
        yield row.pair_id, row.time_s, point, point["force"], field - 1.


class GraphSession:
    """Keep two additive receiver states for the requested stem split."""

    def __init__(self, seed=42, *, audit=False):
        from .collector_audio_pbr import _library_path

        self.owners = {}
        self.seed = seed
        self.batch = _load(_library_path())
        compiled = compile_scene()
        assembly = compiled.assembly
        self.edges = {e.id: e for e in compiled.contacts}
        self.traces = {e.id: _trace(assembly, e.id)
                       for e in assembly.spec.elements
                       if any(p.id.startswith("face") for p in e.ports)}
        self.strike = SolvedReceiver(assembly.bank, MIC)
        self.slide = SolvedReceiver(assembly.bank, MIC)
        self.source = SourceBalance(assembly.bank) if audit else None

    def trial(self):
        trial = copy(self)
        trial.owners = self.owners.copy()
        trial.strike = self.strike.trial()
        trial.slide = self.slide.trial()
        if self.source is not None:
            trial.source = self.source.trial()
        return trial

    def _bind(self, pair, point):
        a, b = point["bodies"]
        ids = (b, a) if point["reverse"] else (a, b)
        key = point["world"], ids
        if a == b or self.owners.setdefault(pair, key) != key:
            raise ValueError(f"inconsistent owners of {pair}")

    def _loads(self, items):
        for pair, start, point, force, profile in items:
            self._bind(pair, point)
            relative = _relative(self.traces, self.edges[pair], point)
            sample = (start + point["delay_s"]) * SR
            yield PointLoad(sample, point["position"],
                            relative @ force, profile)

    def render(self, start, stop, hits, work):
        impacts = self._loads(_strikes(hits))
        sliding = self._loads(_sliding(self.batch, work, self.seed))
        if self.source is not None:
            impacts, sliding = tuple(impacts), tuple(sliding)
            self.source.observe(start, stop, (*impacts, *sliding))
        a = self.strike.observe(start, stop, impacts)
        b = self.slide.observe(start, stop, sliding)
        return pressure_samples(a), pressure_samples(b)


def _frames(rows, count):
    frames = defaultdict(list)
    for row in rows:
        sample = row.time_s * SR
        if not 0 <= sample < count:
            raise ValueError("contact outside clip")
        frames[int(sample + 1e-7) // (SR // 30)].append(row)
    return frames


def _clip(session, count, impacts, work):
    events = _frames(impacts, count)
    sliding = _frames(work, count)
    hit = np.zeros(count, np.float32)
    slip = np.zeros_like(hit)
    for i, start in enumerate(range(0, count, SR // 30)):
        stop = min(start + SR // 30, count)
        hit[start:stop], slip[start:stop] = session.render(
            start, stop, events[i], sliding[i])
    return hit, slip


def render_graph(duration, seed, impacts, work):
    session = GraphSession(seed, audit=True)
    count = round(duration * SR)
    hit, slip = _clip(session, count, impacts, work)
    pairs = sorted({r.pair_id for r in (*impacts, *work)})
    totals = np.sum([(r.friction_work_j, r.rolling_work_j, r.spin_work_j)
                     for r in work], axis=0, initial=0.) if work else (
                         0., 0., 0.)
    details = dict(
        engine="PhysicalGraph", seed=seed, sample_rate=SR, microphone_m=MIC,
        slip_work_j=totals[0], rolling_work_j=totals[1],
        spin_work_j=totals[2], measured_dissipation_j=sum(totals),
        undriven_free_couple_j=totals[1] + totals[2],
        modal_blocks=session.source.blocks,
        surface_evidence=bool(work), events_count=len(impacts),
        voices=[dict(pair_id=p) for p in pairs],
    )
    return hit + slip, hit, slip, details
