"""Join A04 solver evidence before any mixing or temporal projection."""

from types import SimpleNamespace

from sensetwin.sensors.audio.automatic_contact_point_binding import (
    bind_increment,
)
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

    def bind(self, batch):
        source = SimpleNamespace(**vars(batch), **self.model,
                                 substep_forces=batch.arrays)
        claims = _claims(self.specs, source, self.start)
        binding = bind_increment(
            source, claims, sample_index=self.index, start_s=self.start,
            substeps=self.steps, funding_interval=(self.start, batch.time_s))
        if self.failure is None:
            self._probe(binding)
        self.index += 1
        self.start = binding.clock[-1].end_s
        return binding

    def _probe(self, binding):
        for step in binding.clock:
            try:
                self.state = pb.advance(
                    self.state, binding, _zero_response(step))
            except pb.Infeasible as exc:
                self.failure = dict(
                    sample_index=self.index, substep=step.substep_index,
                    end_s=step.end_s, reason=str(exc))
                return


def _zero_response(step):
    interactions = dict.fromkeys(
        p.interaction for p in step.points if p.participates)
    claims = tuple((key, pb.Contact(0.)) for key in interactions)
    return pb.Trial(step.substep_index, step.end_s, (), claims)
