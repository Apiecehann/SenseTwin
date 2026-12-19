"""Detached fixed-history CPU trial over one absolute physics interval."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import ulp

import numpy as np

from ..core.constants import SR
from ..physics.admissible_solve import Family, solve
from ..physics.modal_transfer import retain, transfer
from ..physics.prefix_balance import Contact, State, Trial, advance
from .friction_batch import _ForcedWindow, _forced_job
from .modal_energy_native import _resistance
from .point_wrench import original_rows, paired_projection, projection
from .rigid.pulse import _native_modes, _native_quad
from .shared_work import BankInput, Measurement, measure_shared


@dataclass(frozen=True)
class Scene:
    """One world's frozen GroupPlan, GroupFrame and shape registry."""

    plan: object
    frame: object
    shape_members: dict


@dataclass(frozen=True)
class Verified:
    span: slice
    state: State
    measurement: Measurement
    drives: dict
    basis: dict
    audio: dict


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


def _sample(time):
    index = round(SR * time)
    # Capture uses start + cumsum(dt). Use its absolute clock tolerance
    # without scaling the allowed fraction of a sample with elapsed time.
    if abs(time - index / SR) > 1e-10:
        raise ValueError("substep off absolute sample grid")
    return index


def _span(data, step):
    span = slice(_sample(step.start_s), _sample(step.end_s))
    measured = data["duration_s"][step.substep_index]
    duration = (span.stop - span.start) / SR
    if duration <= 0 or not abs(measured - duration) <= 2 * ulp(duration):
        raise ValueError("substep duration off absolute sample grid")
    return span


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
        result[point.ordinal] = _project(
            point, data, originals, scenes, members, ports, refs)
    return result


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


def _add(drives, event, load):
    if event not in drives:
        drives[event] = load
        return
    drives[event].normal[:] += load.normal
    drives[event].friction[:] += load.friction


def _measure(batch, banks, samples, projections, drives, loads):
    for ordinal, wrench in loads.items():
        point = projections[ordinal]
        for key, load in point.drives(wrench):
            _add(drives[key], point.event, load)
    return measure_shared(batch, banks, drives, samples=samples,
                          sample_rate=SR)


def _check(state, binding, step, projections, measure, samples):
    if not projections:
        result = measure({})
        trial = Trial(step.substep_index, step.end_s, result.banks, ())
        return advance(state, binding, trial), result
    events = dict.fromkeys(p.event for p in projections.values())
    contacts = tuple((event, Contact(0.)) for event in events)
    constant = (1.,) * samples
    family = Family(constant, constant, SR, contacts)
    solution = solve(state, binding, step.substep_index, family, measure)
    return solution.state, solution.measurement


def _playback(bank, key, span, sources, initial):
    # Match shared_work.hpp summation order before mass normalization.
    drive = np.zeros((len(bank.mass_kg), span.stop - span.start))
    for source in sources.values():
        drive += source.normal
        drive += source.friction
    drive /= bank.mass_kg[:, None]
    gains = (_native_modes(bank)[:, 3].copy(), _native_quad(bank), 0)
    window = _ForcedWindow(bank, drive, span.start, span.start, span.stop,
                           gains, key)
    return _forced_job(_Playback({key: initial}), window)


@dataclass
class _Playback:
    modal_state: dict


def _verify(batch, basis, span, drives, initial, measurement):
    jobs = {
        k: _playback(c.bank, k, span, drives.get(k, {}), initial[k])
        for k, c in basis.items() if len(c.bank.mass_kg)}
    if jobs:
        batch.run(jobs.values())
    for key, job in jobs.items():
        _compare(job, measurement.terminal[key])
    return _audio(jobs, basis, span)


def _audio(jobs, basis, span):
    return {k: jobs[k]._audio_output if k in jobs
            else np.zeros(span.stop - span.start) for k in basis}


def _compare(job, terminal):
    final = np.array([job._final_q, job._final_v])
    if not np.array_equal(final, terminal):
        raise ValueError("native playback diverged from measured trajectory")


def fixed_step(batch, binding, index, rows, scenes, *, previous, normals=None):
    """Supply previous=None only at declared rest, then chain Verified.

    Rows are original automatic rows for this binding. Scenes are keyed
    by world. Diagnostic audio uses the frozen bank's reference readout.
    """
    step = binding.clock[index]
    if index != step.substep_index:
        raise ValueError("invalid substep index")
    data = _points(binding, step)
    span = _span(data, step)
    samples = span.stop - span.start
    basis, members = _inventory(scenes)
    state, initial = _opening(step, basis, previous)
    banks = {k: BankInput(_native_modes(c.bank), _resistance(c.bank),
                          initial[k]) for k, c in basis.items()}
    projections = _projections(
        binding, step, rows, scenes, members, normals, data)
    drives = defaultdict(dict)

    def measure(loads):
        return _measure(batch, banks, samples, projections, drives, loads)

    state, measurement = _check(
        state, binding, step, projections, measure, samples)
    audio = _verify(batch, basis, span, drives, initial, measurement)
    return Verified(span, state, measurement, dict(drives), basis, audio)
