"""Verify support geometry and isolate one measured rebound interval."""
import os
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.sim.backends import newton_contact_faces as geometry
from sensetwin.sim.backends import newton_contact_snapshot as snapshot
from sensetwin.sim.backends.newton_contact_accumulator_points import (
    PointRow, drain,
)
from sensetwin.sensors.audio.automatic_contact_solve import (
    seal, validate_solve, with_solves,
)
from sensetwin.sensors.audio.automatic_contact_io import AutomaticContactBatch
from sensetwin.sensors.audio.automatic_contact_point_io import (
    PointReader, write_points,
)
from sensetwin.sensors.audio.automatic_contact_points import require_lossless
from sensetwin.sensors.audio.pbr_engine.core.contact_work import impulse_work_j
from sensetwin.sensors.audio.pbr_engine.core.point_binding import (
    Binding, BoundPoint, Column, Step,
)
from sensetwin.sensors.audio.pbr_engine.physics import prefix_balance as pb
from tests.sim.test_newton_solver_diagnostics import _Captured, _collide


def _observe(monkeypatch, samples):
    manager = snapshot.resolve_symbol("NewtonManager")[0]
    recorder = manager.automatic_contact_recorder
    capture = recorder.capture

    def record(contacts, before, dt, **kwargs):
        capture(contacts, before, dt, **kwargs)
        samples.append(dt)
        if len(samples) == 11:
            owner = recorder._acoustic_accumulator
            samples.append(drain(owner._points, 11, owner._faces))
            raise _Captured

    monkeypatch.setattr(recorder, "capture", record)


def _archive(data):
    data["sequence"] = np.full(11, 11, np.int32)
    data["sample_index"] = np.zeros(11, np.int32)
    data["substep_time_s"] = data["duration_s"].cumsum()
    seal(data)
    end = data["substep_time_s"][-1]
    batch = AutomaticContactBatch(
        0, 11, end, end, (), (), (), {}, {}, {}, {}, {}, contact_points=data)
    path, header = BytesIO(), {}
    write_points(path, lambda: (batch,), header, None, True)
    with ZipFile(path) as archive:
        reader = PointReader(archive, header)
        replay = reader.attach(replace(batch, contact_points=None))
        reader.finish()
    require_lossless(batch, replay)
    return replay.contact_points


def _binding(data, index=6, shape=75):
    validate_solve(data, len(data["shape1"]))
    steps = np.repeat(np.arange(11), data["point_count"])
    ids = np.flatnonzero((steps == index) & (data["shape1"] == shape))
    work = impulse_work_j(data)
    assert len(ids) == 4
    if index == 6:
        assert work[ids, 1].sum() > 0
    pts = tuple(BoundPoint(i, 0, (72, shape), (11, data["body1"][i]),
                           tuple(work[i]), None, "active") for i in ids)
    columns = tuple(Column(k, v.dtype.str, v.shape, v.tobytes())
                    for k, v in data.items())
    ends = np.r_[0., np.cumsum(data["duration_s"])]
    clock = tuple(Step(i, ends[i], ends[i+1], pts if i == index else ())
                  for i in range(11))
    return with_solves(Binding(0, 11, columns, clock, ()))


@pytest.mark.skipif(os.environ.get("SENSETWIN_FP_ORIGIN") != "1",
                    reason="requires Collide assets and CUDA")
def test_rebound(monkeypatch, tmp_path):
    samples = []
    _collide(monkeypatch, tmp_path, samples, _observe)
    data = samples[-1]
    replay = _archive(data)
    binding = _binding(data)
    assert _binding(replay) == binding
    _assess(binding)
    _specimen(data, replay)


def _trial(step, bank, key, joules):
    sources = ((key, pb.Work(0., joules)),)
    modal = pb.Modal(joules, 0., 0., sources)
    return pb.Trial(6, step.end_s, ((bank, modal),), ((key, pb.Contact(0.)),))


def _assess(binding):
    step = binding.clock[6]
    face, = step.faces
    key = face.solve.interaction
    bank = (0, "probe")
    state = pb.State(step.start_s, ((bank, 0.),))
    trial = _trial(step, bank, key, 3.97e-19)
    _, checks = pb.assess(state, binding, trial)
    print("Certified chord, residuals (J)", face.max_chord, checks)
    excess, limit = checks[key, "friction"]
    assert 0 < excess < limit
    assert checks[key, "joint"][1] == 0
    pb.advance(state, binding, trial)
    with pytest.raises(pb.Infeasible, match="friction"):
        pb.advance(state, binding, _trial(step, bank, key, 8e-18))


@pytest.fixture
def footprint():
    corners = np.array([[x, y, -.5] for x in (-1., 1.) for y in (-1., 1.)])
    hull = geometry._hull(SimpleNamespace(vertices=np.vstack(
        (corners, -corners))), np.ones(3))
    rows = np.zeros(4, dtype=PointRow.numpy_dtype())
    rows["pose0"] = [0, 0, -1, 0, 0, 0, 1]
    rows["pose1"] = [0, 0, .5, 0, 0, 0, 1]
    rows["point_world_m"] = corners + [0, 0, .5]
    return np.array([2., 2., 1.]), hull, rows


def test_unsupported_geometry(footprint):
    box, hull, rows = footprint
    assert geometry._limit(box, hull, rows) > 0
    assert geometry._limit(box, None, rows) == 0
    assert geometry._limit(box * [1e8, 1, 1], hull, rows) == 0
    assert geometry._limit(box * [.5, 1, 1], hull, rows) == 0
    rows["point_world_m"][0] = rows["point_world_m"][1]
    assert geometry._limit(box, hull, rows) == 0


def test_missing_or_rotated_pose(footprint):
    box, hull, rows = footprint
    rows["pose1"][:, 3] = .001
    assert geometry._limit(box, hull, rows) == 0
    rows["pose1"] = 0
    assert geometry._limit(box, hull, rows) == 0


def _specimen(data, replay):
    from sensetwin.sensors.audio.pbr_engine.physics import geometry_tolerance

    binding = _binding(replay, 10, 73)
    assert binding == _binding(data, 10, 73)
    face, = binding.clock[10].faces
    solve = face.solve
    key = solve.interaction
    checks = geometry_tolerance.tolerances(binding, {key: solve}, (face,))
    print("Specimen chord and sliding difference (J)", face.max_chord, checks)
    assert checks[key] > 0
    original = dict(data)
    del original["mpr_face_chord"]
    seal(original)
    assert not _binding(original, 10, 73).clock[10].faces


@pytest.fixture
def specimen():
    from sensetwin.content.audio_geometry.collide import block_geometry

    (vertices, _), _ = block_geometry("specimen")
    box = np.array([.6, .4, .025])
    hull = geometry._hull(SimpleNamespace(vertices=vertices), np.ones(3))
    rows = np.zeros(4, dtype=PointRow.numpy_dtype())
    rows["shape1"] = rows["solve_sequence"] = 1
    rows["pose0"] = [.5, 0, -.025, 0, 0, 0, 1]
    rows["pose1"] = [.50112963, -.14489941, .019992055, 0, 0, 0, 1]
    rows["point_world_m"] = hull[0] + rows["pose1"][0, :3]
    rows["point_world_m"][:, 2] /= 2
    rows["normal_a_to_b"] = [-2.0136588e-7, 6.304123e-6, 1.]
    return {0: box}, {1: hull}, rows


def _certificate(specimen, settings):
    boxes, hulls, rows = specimen
    evidence = geometry.certify((boxes, hulls, settings), rows, np.arange(4))
    return evidence["mpr_face_chord"]


def test_portal_requires_dispatch_and_convergence(specimen):
    enabled = np.ones(2, bool)
    assert np.all(_certificate(specimen, (enabled, 1.e-5)) > 0)
    assert not _certificate(specimen, None).any()
    assert not _certificate(specimen, (enabled, 1.e-6)).any()
    assert not _certificate(specimen, (~enabled, 1.e-5)).any()


def test_portal_rejects_other_plane_and_real_rotation(specimen):
    settings = np.ones(2, bool), 1.e-5
    rows = specimen[2]
    rows["normal_a_to_b"][:, 1] *= -1
    assert not _certificate(specimen, settings).any()
    rows["normal_a_to_b"][:, 1] *= -1
    rows["pose1"][:, 3] = -3.e-6
    assert not _certificate(specimen, settings).any()
