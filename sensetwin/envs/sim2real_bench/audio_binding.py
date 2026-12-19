"""Join A04 solver evidence before any mixing or temporal projection."""

from dataclasses import replace
from math import fsum
from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.audio.automatic_contact_point_binding import (
    bind_increment,
)
from sensetwin.sensors.audio.automatic_contact_solve import with_solves
from sensetwin.sensors.audio.pbr_engine.core.point_binding import PairClaim
from sensetwin.sensors.audio.pbr_engine.physics import prefix_balance as pb

from .audio_work import _group_row


def _model(model):
    bodies = dict(enumerate(model["shape_body"]))
    worlds = dict(enumerate(model["shape_world"]))
    body_world = {}
    for shape, body in bodies.items():
        if body >= 0 and worlds[shape] >= 0:
            _register(body_world, body, worlds[shape])
    return dict(shape_body=bodies, shape_world=worlds,
                body_world=body_world)


def _register(mapping, body, world):
    if mapping.setdefault(body, world) != world:
        raise ValueError("inconsistent Bench body world")


def _claims(specs, batch, start):
    groups = {}
    arrays = batch.arrays
    for i in range(len(arrays["sequence"])):
        _group_row(groups, specs, arrays, i)
    edges = (start, *map(float, batch.contact_points["substep_time_s"]))
    for (world, step, name), rows in sorted(groups.items()):
        pairs = tuple((int(arrays["shape0"][i]), int(arrays["shape1"][i]))
                      for i in rows)
        # Aggregate drive labels occupancy only. The sensor computes
        # signed work directly from the point columns.
        power = _power(arrays, rows, edges[step + 1] - edges[step])
        yield PairClaim(
            world=world, shape_pairs=pairs, source_id=name,
            segment_id=f"{name}/{batch.sample_index}/{step}",
            start_s=edges[step], end_s=edges[step + 1],
            sample_time_s=edges[step], occupied=True, power_w=power)


def _power(arrays, rows, dt):
    names = ("friction_work_j", "rolling_work_j", "spin_work_j")
    return sum(arrays[k][rows].sum(dtype=float) for k in names) / dt


class BenchBinding:
    """Advance a bounded evidence cursor independently of playback."""

    def __init__(self, header):
        self.model = _model(header["observer_model"])
        self.specs = header["specs"]
        self.steps = header["substeps"]
        self.start = header["origin"]
        self.index = 0
        self.state = pb.State(self.start, ())
        self.failure = None
        self.incomplete = None
        self.accepted = self.carried = self.verified = self.total = 0
        self.loaded = self.unverified_loads = 0
        self.work = (0.,) * 4

    def diagnostic(self):
        normal, slide, roll, spin = self.work
        return dict(
            model="rigid_zero_response", modal_energy_certified=False,
            accepted_substeps=self.accepted, carried_pairs=self.carried,
            participating_points=self.total, verified_points=self.verified,
            loaded_points=self.loaded,
            unverified_loaded_points=self.unverified_loads,
            first_unverified=self.incomplete, first_failure=self.failure,
            signed_work_j=dict(normal=normal, slide=slide, roll=roll,
                               spin=spin))

    def bind(self, batch):
        source = SimpleNamespace(**vars(batch), **self.model,
                                 substep_forces=batch.arrays)
        claims = _claims(self.specs, source, self.start)
        binding = bind_increment(
            source, claims, sample_index=self.index, start_s=self.start,
            substeps=self.steps, funding_interval=(self.start, batch.time_s))
        loaded = _loaded(binding.contact_points())
        binding = _separate_proximity(binding, loaded)
        self._probe(binding, loaded)
        self.index += 1
        self.start = binding.clock[-1].end_s
        return binding

    def _probe(self, binding, loaded):
        for step in binding.clock:
            points = tuple(p for p in step.points if p.participates)
            self.total += len(points)
            self.work = _work(points, self.work)
            count = sum(len(s.points) for s in step.coupled_solves)
            self.verified += count
            active = tuple(p for p in points if loaded[p.ordinal])
            self.loaded += len(active)
            verified = {s.interaction for s in step.coupled_solves}
            missing = sum(p.interaction not in verified for p in active)
            self.unverified_loads += missing
            if self.failure is None and self.incomplete is None:
                self._advance(binding, step, missing == 0)

    def _advance(self, binding, step, complete):
        stamp = dict(sample_index=self.index, substep=step.substep_index,
                     end_s=step.end_s)
        if not complete:
            self.incomplete = stamp
            return
        opening = dict(self.state.unallocated)
        try:
            self.state = pb.advance(self.state, binding, _zero_response(step))
        except pb.Infeasible as exc:
            self.failure = dict(stamp, reason=str(exc),
                                pairs=list(_pairs(step, opening)))
            return
        self.accepted += 1
        self.carried += sum(opening.get(key, 0.) > 0.
                            for key, _ in self.state.unallocated)


def _loaded(data):
    force = np.any(data["force_on_body0_world_n"] != 0, axis=1)
    torque = np.any(data["torque_on_body0_contact_nm"] != 0, axis=1)
    return force | torque


def _separate_proximity(binding, loaded):
    seq = binding.contact_points().get("solve_sequence")
    if seq is None:
        return binding
    clock = tuple(_classify(s, seq, loaded) for s in binding.clock)
    if clock == binding.clock:
        return binding
    return with_solves(replace(binding, clock=clock))


def _classify(step, seq, loaded):
    verified = {p.interaction for p in step.points if seq[p.ordinal] > 0}
    proximity = (seq == -1) & ~loaded
    points = tuple(_status(p, verified, proximity) for p in step.points)
    return replace(step, points=points)


def _status(point, verified, proximity):
    if proximity[point.ordinal] and point.interaction in verified:
        return replace(point, status="ignored")
    return point


def _work(points, prior=(0.,) * 4):
    rows = (p.signed_work_j for p in points)
    return tuple(map(fsum, zip(prior, *rows, strict=True)))


def _pairs(step, opening):
    for solve in step.coupled_solves:
        yield dict(solve_id=solve.solve_id,
                   opening_j=opening.get(solve.interaction, 0.),
                   signed_j=fsum(_work(solve.points)))


def _zero_response(step):
    interactions = dict.fromkeys(
        p.interaction for p in step.points if p.participates)
    claims = tuple((key, pb.Contact(0.)) for key in interactions)
    return pb.Trial(step.substep_index, step.end_s, (), claims)
