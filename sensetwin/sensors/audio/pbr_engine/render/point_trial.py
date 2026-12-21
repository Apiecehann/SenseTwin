"""Detached point-load CPU trial over one absolute physics interval."""

from dataclasses import dataclass, field, replace
from math import ulp

import numpy as np

from ..core.constants import SR
from ..core.point_binding import absolute_sample as _sample
from ..physics.admissible_solve import Family, held_loads, solve
from ..physics.modal_transfer import retain, transfer
from ..physics.prefix_balance import (
    State, Trial, advance, assess,
)
from .point_readout import _verify  # noqa: F401
from .point_motion import Motion, readout
from .modal_energy_native import _resistance
from .point_wrench import (
    original_rows, paired_projection, projection, surface_projection,
)
from .rigid.pulse import _native_modes
from .native_port import evaluate
from .native_interval import IntervalMeasurement
from .shared_work import BankInput, Measurement


@dataclass(frozen=True)
class Scene:
    """One world's frozen GroupPlan, GroupFrame and shape registry."""

    plan: object
    frame: object
    shape_members: dict
    microphones: tuple = ()
    motion: Motion | None = None


@dataclass(frozen=True)
class Verified:
    span: slice
    state: State
    measurement: Measurement | IntervalMeasurement
    drives: dict
    basis: dict
    audio: dict
    pressure: dict
    fraction: float
    geometry: dict
    opening: State
    trial: Trial
    pending: dict
    weighted: dict = field(default_factory=dict, kw_only=True)

    def residuals(self, binding):
        """Signed excess and tolerance in joules by owner and constraint."""
        return assess(self.opening, binding, self.trial)[1]


@dataclass(frozen=True)
class _Candidate:
    result: Measurement
    drives: dict

    @property
    def banks(self):
        return self.result.banks

    @property
    def terminal(self):
        return self.result.terminal


def _inventory(scenes):
    basis, members = {}, {}
    for world, scene in scenes.items():
        for item in scene.plan.groups:
            _register(world, item, basis, members)
    return basis, members


def _register(world, item, basis, members):
    names = tuple(sorted(member.id for member in item.group.members))
    key = world, repr((item.group.id, names))
    if key in basis:
        raise ValueError("duplicate physical bank")
    basis[key] = retain(item.compiled)
    _assign(world, names, members, key, item.compiled)


def _assign(world, names, members, key, compiled):
    for name in names:
        if (world, name) in members:
            raise ValueError("ambiguous physical bank")
        members[world, name] = key, compiled


def _opening(step, basis, previous):
    if previous is None:
        state = State(step.start_s, tuple((key, 0.) for key in basis))
        initial = {k: np.zeros((2, len(c.bank.mass_kg)))
                   for k, c in basis.items()}
        return state, initial
    if previous.basis.keys() != basis.keys():
        raise ValueError("changed mechanical bank")
    terminal = previous.measurement.terminal
    initial = {k: transfer(previous.basis[k], c, terminal[k])
               for k, c in basis.items()}
    return _resume(previous.state, step.start_s), initial


def _resume(state, start):
    # Independent captures reconstruct their shared boundary differently.
    if _sample(state.time_s) != _sample(start):
        raise ValueError("discontinuous clock")
    return replace(state, time_s=start)


def _span(data, step):
    span = slice(_sample(step.start_s), _sample(step.end_s))
    measured = data["duration_s"][step.substep_index]
    duration = (span.stop - span.start) / SR
    if duration <= 0 or not abs(measured - duration) <= 2 * ulp(duration):
        raise ValueError("substep duration off absolute sample grid")
    return span


def _current(binding, index):
    step = binding.clock[index]
    if index != step.substep_index:
        raise ValueError("invalid substep index")
    return step


def _points(binding, step):
    data = binding.contact_points()
    if data["substep_time_s"][step.substep_index] != step.end_s:
        raise ValueError("misaligned point timestamp")
    return data


def _normal_refs(binding, step, scenes, normals):
    if normals is None:
        return {}
    if normals.binding is not binding:
        raise ValueError("foreign normal mapping")
    completed = normals.capture.steps[step.substep_index]
    return {_ordinal(i, scenes, normals): normals.refs[i.point.ordinal]
            for i in completed.increments if i.point.status == "normal_only"}


def _ordinal(increment, scenes, normals):
    world = increment.point.world
    if scenes.get(world) is not normals.scenes[world]:
        raise ValueError("changed normal scene")
    return increment.point.ordinal


def _projections(binding, step, rows, scenes, members, normals, data):
    originals = original_rows(binding, rows)
    refs = _normal_refs(binding, step, scenes, normals)
    result, ports = {}, {}
    for point in step.points:
        if point.status == "ignored":
            continue
        result[point.ordinal] = _located_projection(
            point, data, originals, scenes, members, ports, refs)
    _predicted(step, scenes, members, ports, result)
    return result


def _predicted(step, scenes, members, ports, result):
    for i, item in enumerate(step.predictions, 1):
        point = item.source.point
        result[-i] = surface_projection(
            point, item.position, item.normal, item.source.ports,
            scenes[point.world], members, ports)


def _located_projection(point, *args):
    try:
        return _project(point, *args)
    except (KeyError, ValueError, StopIteration) as exc:
        raise ValueError(f"{point.interaction} projection {exc}") from exc


def _project(point, data, originals, scenes, members, ports, refs):
    if point.ordinal in refs:
        return paired_projection(point, data, refs[point.ordinal],
                                 scenes[point.world], members, ports)
    return _friction(point, data, originals, scenes, members, ports)


def _friction(point, data, originals, scenes, members, ports):
    if point.status not in ("active", "zero_power"):
        raise ValueError(f"no current friction ports for {point.status}")
    if point.world not in scenes or point.owner not in originals:
        raise ValueError("missing scene or source")
    return projection(point, data, originals[point.owner],
                      scenes[point.world], members, ports)


def _check(state, binding, step, projections, measure, samples, family):
    index = step.substep_index
    if family is not None:
        _require_family(projections, family)
        fraction, final, result = solve(state, binding, index, family, measure)
        trial = Trial(index, step.end_s, result.banks, family.contacts)
        return fraction, final, result, trial
    loads = _prescribed(step, binding, samples) if projections else {}
    result = measure(loads)
    trial = Trial(index, step.end_s, result.banks, (), prescribed=True)
    return 0., advance(state, binding, trial), result, trial


def _banks(basis, initial):
    return {k: BankInput(_native_modes(c.bank), _resistance(c.bank),
                         initial[k]) for k, c in basis.items()}


def _prescribed(step, binding, samples):
    if not step.predictions:
        return held_loads(step, binding, samples)
    loads = _measured(step, binding, samples)
    for i, item in enumerate(step.predictions, 1):
        count = _sample(item.stop_s) - _sample(step.start_s)
        load = np.zeros((6, samples))
        load[:, :count] = np.asarray(item.wrench)[:, None]
        loads[-i] = load
    return loads


def _measured(step, binding, samples):
    if any(p.participates for p in step.points):
        return held_loads(step, binding, samples)
    return {}


def _require_family(projections, family):
    if not projections:
        raise ValueError("load family without current points")
    if not isinstance(family, Family) or family.sample_rate != SR:
        raise ValueError("expected a 48 kHz point-load family")


def fixed_step(batch, binding, index, rows, scenes, *, previous, normals=None,
               family=None):
    """Chain verified steps from declared rest on the absolute sample grid.

    Use original automatic rows and frozen scenes keyed by world. Pressure
    is keyed by world and microphone ID. Without a declared load family,
    apply a fixed wrench and zero contact claims.
    """
    step = _current(binding, index)
    data = _points(binding, step)
    span = _span(data, step)
    samples = span.stop - span.start
    basis, members = _inventory(scenes)
    state, initial = _opening(step, basis, previous)
    banks = _banks(basis, initial)
    projections = _projections(
        binding, step, rows, scenes, members, normals, data)
    fixed = family is None and not step.predictions

    def measure(loads):
        return _Candidate(*evaluate(
            batch, banks, samples, projections, loads, fixed=fixed))

    fraction, final, selected, trial = _check(
        state, binding, step, projections, measure, samples, family)
    audio, pressure, pending, geometry, weighted = readout(
        batch, basis, span, selected.drives, initial, selected.result,
        scenes, previous)
    return Verified(span, final, selected.result, selected.drives, basis,
                    audio, pressure, fraction, geometry, state, trial,
                    pending, weighted=weighted)
