"""Advance a fixed basis over ordered, possibly moving point records."""

from dataclasses import dataclass

import numpy as np

from ..physics.prefix_balance import Trial, advance
from .native_interval import measure_interval
from .native_linear import measure_linear
from .native_port import _project
from .point_motion import readout
from .point_trial import (
    Verified, _banks, _current, _inventory, _opening, _points, _prescribed,
    _projections, _resume, _span,
)
from .shared_work import _array
from .pressure_link import links


@dataclass(frozen=True)
class _Record:
    normals: object
    step: object
    span: slice
    drives: dict
    links: tuple

    @property
    def length(self):
        return self.span.stop - self.span.start


def _loads(normals, step, projections, samples, reconstruct):
    loads = {}
    if projections:
        loads = _prescribed(step, normals.binding, samples)
    if reconstruct is None:
        return loads
    inputs = {i: w.copy() for i, w in loads.items()}
    current = reconstruct(normals, step.substep_index, inputs)
    return _validate(current, loads, samples)


def _validate(current, loads, samples):
    if current.keys() != loads.keys():
        raise ValueError("changed point inventory in reconstruction")
    result = {i: _wrench(current[i], samples) for i in loads}
    _predictions(result, loads)
    return result


def _predictions(result, loads):
    for i in (i for i in loads if i < 0):
        if not np.array_equal(result[i], loads[i]):
            raise ValueError("changed predicted load")


def _wrench(values, samples):
    wrench = _array(values, (6, samples))
    if not np.isfinite(wrench).all():
        raise ValueError("nonfinite reconstructed load")
    return wrench


def _record(normals, index, members, reconstruct):
    binding = normals.binding
    step = _current(binding, index)
    data = _points(binding, step)
    span = _span(data, step)
    projections = _projections(
        binding, step, binding.original_rows, normals.scenes,
        members, normals, data)
    loads = _loads(normals, step, projections, span.stop - span.start,
                   reconstruct)
    coupled = links(normals, step, data, projections, members)
    return _Record(normals, step, span, _project(projections, loads), coupled)


def _located(normals, index, action, *args):
    try:
        return action(*args)
    except ValueError as exc:
        message = f"capture {normals.binding.sample_index} substep {index}"
        raise type(exc)(f"{message} {exc}") from exc


def _records(items, members, reconstruct):
    scenes = items[0][0].scenes
    expected = {w: id(s.plan) for w, s in scenes.items()}
    records = []
    for normals, index in items:
        plans = {w: id(s.plan) for w, s in normals.scenes.items()}
        if plans != expected:
            raise ValueError("changed physical plan within observation")
        records.append(_located(normals, index, _record, normals, index,
                                members, reconstruct))
    return records


def _commit(batch, basis, state, initial, record, measurement, previous):
    step = record.step
    state = _resume(state, step.start_s)
    trial = Trial(step.substep_index, step.end_s, measurement.banks, (),
                  prescribed=True)
    final = advance(state, record.normals.binding, trial)
    combined = record.drives
    if measurement.transmission is not None:
        combined = measurement.transmission.combined(combined)
    audio, pressure, pending, geometry, weighted = readout(
        batch, basis, record.span, combined, initial, measurement,
        record.normals.scenes, previous)
    return Verified(record.span, final, measurement, record.drives, basis,
                    audio, pressure, 0., geometry, state, trial, pending,
                    weighted=weighted)


def _measure(batch, banks, records, previous):
    prior = getattr(previous, "measurement", None)
    report = getattr(prior, "transmission", None)
    opening = report.closing if report is not None else {}
    if opening or any(r.links for r in records):
        return measure_linear(batch, banks, records, opening)
    return measure_interval(batch, banks, [r.drives for r in records],
                            [r.length for r in records])


def advance_interval(batch, items, previous, reconstruct=None):
    """Advance (normal mapping, substep index) records in one batch."""
    if not items:
        raise ValueError("missing point substeps")
    basis, members = _inventory(items[0][0].scenes)
    records = _records(items, members, reconstruct)
    state, initial = _opening(records[0].step, basis, previous)
    banks = _banks(basis, initial)
    measured = _measure(batch, banks, records, previous)
    result = []
    for record, measurement in zip(records, measured, strict=True):
        previous = _located(
            record.normals, record.step.substep_index, _commit,
            batch, basis, state, initial, record, measurement, previous)
        state, initial = previous.state, measurement.terminal
        result.append(previous)
    return result
