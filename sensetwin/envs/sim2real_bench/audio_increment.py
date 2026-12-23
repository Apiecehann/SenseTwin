"""Encode and validate one A04 solved frame without live state."""

from dataclasses import asdict
from io import BytesIO
import json
from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.audio.automatic_contact_points import (
    validate_increment,
)
from sensetwin.sensors.audio.automatic_contact_substep_io import (
    FIELD_ORDER, _validate_array,
)

from sensetwin.sensors.audio.automatic_contact_point_io import (
    check_pairs,
)
from .audio_publication import canonical, checked, require
from .audio_strike_evidence import unpack


def activity(events, work):
    return canonical([[asdict(row) for row in rows]
                      for rows in (events, work)])


def _encode(batch, pressure, patch, work):
    stream = BytesIO()
    np.savez(
        stream, pressure=pressure, patch=patch,
        sequence_id=batch.capture_sequence, start=batch.start,
        activity=activity(work.events[0], work.friction[0]),
        strikes=json.dumps([asdict(row) for row in batch.impacts]),
        **batch.arrays, **batch.samples,
        **{"point." + k: v for k, v in batch.contact_points.items()},
    )
    return stream.getvalue()


def _clock(header, index, sequence):
    continuous = header.get("solver_clock") or header.get("cumulative")
    intervals = index + 1 if continuous else 1
    if sequence != intervals * header["substeps"]:
        raise ValueError("invalid Bench substep capture count")
    dt = header["duration"]
    return SimpleNamespace(
        sample_index=index, capture_sequence=sequence, dropped_samples=0,
        duration_s=dt, time_s=header["origin"] + (index + 1) * dt,
    )


@checked
def decode(payload, header, index):
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        require(len(set(data.files)) == len(data.files), "duplicate frame")
        fields = dict(data)
    batch = _clock(header, index, fields["sequence_id"].item())
    batch.contact_points = {
        k[6:]: v for k, v in fields.items() if k.startswith("point.")}
    validate_increment(
        batch, sample_index=index, start_s=batch.time_s - batch.duration_s,
        substeps=header["substeps"])
    batch.arrays = {name: fields[name] for name in FIELD_ORDER}
    _check_pairs(batch)
    batch.samples = tuple(unpack(fields, header, index))
    batch.impacts = json.loads(fields["strikes"].item())
    batch.start = fields["start"].item()
    require(abs(batch.start - index / 30) < 1e-9, "invalid frame clock")
    batch.activity = fields["activity"].item()
    batch.pressure = fields["pressure"]
    batch.patch = fields["patch"]
    return batch


def _check_pairs(batch):
    rows = batch.arrays
    _validate_rows(rows)
    if np.any(rows["sample_index"] != batch.sample_index):
        raise ValueError("Bench pair sample mismatch")
    _check_sequence(batch)
    points = batch.contact_points
    _check_times(rows, points)
    _check_duration(points, batch.duration_s)
    if not np.array_equal(points.get("captured_counts"),
                          points["point_count"]):
        raise ValueError("Bench point counts disagree with capture")
    check_pairs(points, rows)


def _check_sequence(batch):
    if np.any(batch.arrays["sequence"] != batch.capture_sequence):
        raise ValueError("Bench pair capture sequence mismatch")


def _validate_rows(rows):
    count = len(rows["sequence"])
    for name, values in rows.items():
        _validate_array(name, values, count)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite Bench pair evidence")


def _check_duration(points, duration):
    dt = points["duration_s"]
    if not np.allclose(dt, duration / len(dt), atol=1e-10, rtol=0):
        raise ValueError("Bench solver timestep mismatch")


def _check_times(rows, points):
    idx = rows["substep_index"]
    if np.any(idx < 0) or np.any(idx >= len(points["duration_s"])):
        raise ValueError("invalid Bench pair substep")
    ends = points["substep_time_s"][idx]
    if not np.allclose(ends, rows["substep_time_s"], rtol=0, atol=1e-10):
        raise ValueError("Bench pair clock mismatch")
