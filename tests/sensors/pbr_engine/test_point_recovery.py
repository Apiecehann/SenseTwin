"""Recovery feeds the native solver without extending measured evidence."""
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_interval_schema import (
    _FAULT_RAW,
)
from sensetwin.sensors.audio.automatic_contact_io import AutomaticContactBatch
from sensetwin.sensors.audio.automatic_contact_point_binding import (
    bind_window,
)
from sensetwin.sensors.audio.automatic_contact_point_io import (
    PointReader, write_points,
)
from sensetwin.sensors.audio.automatic_contact_point_stream import (
    render_point_interval,
)
from sensetwin.sensors.audio.automatic_contact_recovery import _nearby
from sensetwin.sensors.audio.automatic_contact_solve import seal
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch

from test_native_parity import native_lib
from test_point_readout import _mics
from test_point_stream import _compare, _observation
from test_point_trial import _data, scene, POSE


def _raw(count, faults):
    data = {k: v.take(range(count), axis=0, mode="wrap")
            for k, v in _data().items()}
    data["shape1"][:] = 1
    data["body0"] = data["shape0"].copy()
    data["body1"] = data["shape1"].copy()
    data["solver_row"] = np.arange(count, dtype=np.int32)
    data["solve_sequence"] = np.full(count, -1, dtype=np.int32)
    data["gap_valid"] = np.zeros(count, dtype=np.int32)
    data["signed_gap_m"] = np.zeros(count, np.float32)
    data["inclusion_margin_m"] = np.zeros(count, np.float32)
    data["pose_body"] = np.arange(3, dtype=np.int32)
    data["body_pose_pre"] = np.tile(np.array(POSE, np.float32), (1, 3, 1))
    for side in range(2):
        data[f"pose{side}"] = np.tile(np.array(POSE, np.float32), (count, 1))
        data[f"point{side}_local_m"] = data["point_world_m"].astype("f")
    data["raw_normal_a_to_b"] = data["normal_a_to_b"].astype("f")
    data["fault_count"] = np.array([faults], np.int32)
    data["fault_world"] = np.zeros(faults, np.int32)
    data["fault_shape0"] = np.zeros(faults, np.int32)
    data["fault_shape1"] = np.ones(faults, np.int32)
    data["fault_solver_row"] = np.arange(count, count + faults,
                                         dtype=np.int32)
    data["fault_code"] = np.ones(faults, np.int32)
    for name in _FAULT_RAW:
        data[name] = np.full((faults, 3), np.nan, np.float32)
    return data


def _batch(index, start, samples, mode, rows=1):
    count, faults = rows * (mode == "valid"), rows * (mode == "fault")
    data = _raw(count, faults)
    end = (start + samples) / 48000
    data.update(sample_index=np.array([index], np.int32),
                sequence=np.array([index + 1], np.int32),
                substep_index=np.array([0], np.int32),
                duration_s=np.array([samples / 48000]),
                substep_time_s=np.array([end]),
                captured_counts=np.array([count], np.int32),
                point_count=np.array([count], np.int32))
    seal(data)
    worlds = dict.fromkeys(range(3), 0)
    poses = tuple(SimpleNamespace(body_id=i) for i in worlds)
    return AutomaticContactBatch(
        index, index + 1, end, samples / 48000, (), (), poses, {}, {},
        dict(enumerate(range(3))), worlds, worlds, contact_points=data)


def _inputs(gaps):
    batches = [_batch(0, 0, 8, "valid")]
    start = 8
    for size in gaps:
        batches.append(_batch(len(batches), start, size, "fault"))
        start += size
    batches.append(_batch(len(batches), start, 8, "valid"))
    return tuple(batches)


def _render(native, scene, batches, prior=None, *, reconstruct=None):
    ctx = _observation(scene, _data()).point_bindings[0].context
    ctx.shape_body = batches[0].shape_body
    bindings = bind_window(batches, (), {"point_stream": 3})
    rows = tuple(replace(b, context=ctx) for b in bindings)
    obs = SimpleNamespace(point_bindings=rows)
    return render_point_interval(
        native, obs, {0: _mics(scene)}, previous=prior,
        reconstruct=reconstruct)


def _saved(batches):
    header, stream = {}, BytesIO()
    write_points(stream, lambda: batches, header, None, True)
    with ZipFile(stream) as archive:
        reader = PointReader(archive, header)
        result = tuple(reader.attach(replace(batch, contact_points=None))
                       for batch in batches)
        reader.finish()
        return result


@pytest.mark.parametrize("gaps", [(8,), (8,) * 6, (8,) * 8, (16, 40, 8)])
def test_prediction_deadline_and_archive(native_lib, scene, gaps):
    native = NativeBatch(native_lib)
    batches = _inputs(gaps)
    live = _render(native, scene, batches)
    replay, last = (), None
    for batch in _saved(batches):
        replay += _render(native, scene, (batch,), last)
        last = replay[-1]
    for item, other in zip(live, replay, strict=True):
        _compare(item.verified, other.verified)
    _check_gap(live, gaps)
    resumed, = live[-1].normals.capture.steps[0].increments
    assert resumed.onset_s == 0
    assert live[-1].verified.drives


def _check_gap(steps, gaps):
    remaining = 48
    for size, item in zip(gaps, steps[1:-1], strict=True):
        step, = item.normals.binding.clock
        assert not step.points
        assert not item.normals.capture.steps[0].increments
        assert bool(item.verified.drives) == (remaining > 0)
        assert item.verified.state.banks[0][1] > 0.
        if remaining > 0:
            _check_drive(item, remaining, size)
        remaining -= size


def _check_drive(item, remaining, size):
    bank, = item.verified.drives.values()
    drive, = bank.values()
    expected = np.arange(size) < remaining
    np.testing.assert_array_equal(np.any(drive.normal, axis=0), expected)
    assert not np.any(drive.friction)


def test_reset_or_separation_ends_prediction(native_lib, scene):
    native = NativeBatch(native_lib)
    a, b, c = _inputs((8,))
    isolated, = _render(native, scene, (b,))
    assert isolated.verified.drives == {}
    quiet = _batch(1, 8, 8, "quiet")
    separated = _render(native, scene, (a, quiet, c))
    resumed, = separated[-1].normals.capture.steps[0].increments
    assert resumed.onset_s == pytest.approx(c.time_s - c.duration_s)


def test_rejected_input_retries_the_same_prediction(native_lib, scene):
    native = NativeBatch(native_lib)
    a, b, c = _inputs((8,))
    prior, = _render(native, scene, (a,))
    bad = replace(c, sample_index=11)
    with pytest.raises(ValueError):
        _render(native, scene, (b, bad), prior)
    actual = _render(native, scene, (b, c), prior)
    expected = _render(native, scene, (a, b, c))
    _compare(actual[1].verified, expected[2].verified)


def test_mismatched_local_anchor_isolated(native_lib, scene):
    native = NativeBatch(native_lib)
    a, b, c = _inputs((8,))
    b.contact_points["fault_point1_local_m"][0] = (2., 0., 0.)
    seal(b.contact_points)
    first, gap, last = _render(native, scene, (a, b, c))
    assert not gap.verified.drives
    assert first.verified.drives and last.verified.drives


@pytest.mark.parametrize("positions, expected", [
    ((0, 20, 21), False),
    ((0, -1.5, 20), True),
    ((20, -1.5, 0), True),
])
def test_anchor_bijection(positions, expected):
    old, new = np.zeros((2, 3, 2, 3))
    old[:, :, 0] = np.array([0, 1, 20])[:, None] / 1000
    new[:, :, 0] = np.array(positions)[:, None] / 1000
    assert bool(_nearby(old, new, .002)) == expected


@pytest.mark.parametrize("left, right, expected", [
    ((-8, 8, 9), (-8, 8, 9), 0),
    ((-8, -5, 8), (-8, 8, -5), 0),
    ((8, -5, -8), (8, -5, -8), 3),
    ((np.nan, 8, 9), (np.nan, 8, 9), 0),
    ((np.nan, 8, -5), (np.nan, 8, -5), 3),
])
def test_distinct_anchor_matches(native_lib, scene, left, right, expected):
    measured = _batch(0, 0, 8, "valid", rows=3)
    faulty = _batch(1, 8, 8, "fault", rows=3)
    for key in ("point_world_m", "point0_local_m", "point1_local_m"):
        measured.contact_points[key][:, 0] = (-.008, -.005, .008)
    for side, mm in enumerate((left, right)):
        key = f"fault_point{side}_local_m"
        faulty.contact_points[key][:, 0] = np.array(mm) / 1000
    seal(measured.contact_points)
    seal(faulty.contact_points)
    first, gap = _render(NativeBatch(native_lib), scene, (measured, faulty))
    assert first.verified.drives
    step, = gap.normals.binding.clock
    assert not step.points
    assert len(step.predictions) == expected
    assert bool(gap.verified.drives) == bool(expected)


def test_prediction_transports_the_wrench(native_lib, scene):
    native = NativeBatch(native_lib)
    a, b, c = _inputs((8,))
    # Quarter turn about y maps the opening +z direction to +x.
    q = np.sqrt(.5)
    b.contact_points["body_pose_pre"][0, :2, 3:] = (0., q, 0., q)
    seal(b.contact_points)
    _, gap, _ = _render(native, scene, (a, b, c))
    item, = gap.normals.binding.clock[0].predictions
    np.testing.assert_allclose(item.position, (.01, 0., 0.), atol=1e-8)
    np.testing.assert_allclose(item.wrench[:3], (-1., 0., 0.), atol=1e-8)
