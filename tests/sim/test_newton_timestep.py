"""Compare initial Collide contact work over equal physical intervals."""

import hashlib
import json
import os

import mujoco
import numpy as np
import pytest

from sensetwin.sim.backends import newton_contact_snapshot as snapshot
from tests.sim.test_newton_solver_diagnostics import (
    _Captured, _capture_pair, _collide, _interior_comparison,
)


def _fingerprint(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(array.numpy().tobytes())
    return digest.hexdigest()[:20]


def _inputs(monkeypatch, solver):
    step = solver._mujoco_warp_step
    data = solver.mjw_data
    commands = set()

    def record():
        if not commands:
            print("Initial state", _fingerprint(data.qpos, data.qvel))
        commands.add(_fingerprint(data.ctrl))
        step()

    monkeypatch.setattr(solver, "_mujoco_warp_step", record)
    return commands


def _settings(solver, dt):
    opt = solver.mjw_model.opt
    contact = solver.mjw_data.contact
    count = int(solver.mjw_data.nacon.numpy()[0])
    refs = np.vstack([
        contact.solref.numpy()[:count],
        contact.solreffriction.numpy()[:count],
    ])
    safe = not opt.disableflags & mujoco.mjtDisableBit.mjDSBL_REFSAFE
    actual = opt.timestep.numpy()[0]
    assert actual == np.float32(dt)
    times = refs[:, 0]
    return dict(
        dt=float(actual), refsafe=safe,
        references=np.unique(refs, axis=0).tolist(),
        clamped=safe and bool(np.any((times > 0) & (times < 2 * actual))),
        iterations=int(opt.iterations), integrator=int(opt.integrator),
        tolerance=float(opt.tolerance.numpy()[0]),
        precision=str(solver.mjw_data.qvel.numpy().dtype),
    )


def _frozen(solver, points, dt):
    data = solver.mjw_data
    n = int(data.nefc.numpy()[0])
    if not np.all(data.efc.state.numpy()[0, :n] == 1):
        return np.nan
    result = _interior_comparison(solver, dt)
    if result is None:
        return np.nan
    return sum(result.work[p.rows[1:]].sum() for p in points)


_FIXED = os.environ.get("SENSETWIN_FIXED_FRICTION_TIME") == "1"
_BASE_TIME = np.float32(2 / 6000)
_RAW_TIME = np.float32(0.00013645908620674163)


def _fix_time(solver):
    # Alter only the target material and verify both pairs after conversion.
    slopes = solver.model.shape_material_kf
    values = slopes.numpy().copy()
    values[75] = np.float32(409.37723)
    print("Adjusted slopes", values[[72, 73, 75]])
    slopes.assign(values)


def _check_times(solver, contacts):
    n = int(contacts.rigid_contact_count.numpy()[0])
    contact = solver.mjw_data.contact
    refs = np.column_stack((
        contacts.rigid_contact_shape0.numpy()[:n],
        contacts.rigid_contact_shape1.numpy()[:n],
        contact.solreffriction.numpy()[:n, 0],
    ))
    expected = _BASE_TIME if _FIXED else _RAW_TIME
    pairs = np.unique(refs, axis=0)
    np.testing.assert_array_equal(pairs[:, :2], [[72, 73], [72, 75]])
    np.testing.assert_array_max_ulp(
        pairs[:, 2].astype(np.float32),
        np.array([0.0008166945190168917, expected], dtype=np.float32),
        maxulp=1,
    )


def _sample(solver, contacts, dt):
    _check_times(solver, contacts)
    points = _capture_pair(solver, contacts, dt)
    if not points:
        return dict(
            count=0, normal=0., tangent=0., frozen=0., reversals=0,
            speed=0., residual=np.nan, iterations=0, impulse=0.,
        )
    data = solver.mjw_data
    ids = [data.efc.id.numpy()[0, p.rows[0]] for p in points]
    print("Pair ref", data.contact.solref.numpy()[ids[0]],
          data.contact.solreffriction.numpy()[ids[0]])
    pre = np.array([p.velocity[1:] for p in points])
    post = np.array([p.post_projection[1:] for p in points])
    work = np.sum([p.midpoint_work for p in points], axis=0)
    pair = points[0]
    return dict(
        count=len(points), normal=work[0], tangent=work[1:].sum(),
        frozen=_frozen(solver, points, dt),
        reversals=int(np.sum((pre * post).sum(axis=1) < 0)),
        speed=np.linalg.norm(post, axis=1).max(),
        residual=np.abs(pair.dynamics_error).max(),
        iterations=pair.iterations,
        impulse=sum(p.impulse[0] for p in points),
    )


def _observe(monkeypatch, samples):
    manager = snapshot.resolve_symbol("NewtonManager")[0]
    recorder = manager.automatic_contact_recorder
    solver = snapshot._rigid_solver(manager)
    if _FIXED:
        _fix_time(solver)
    commands = _inputs(monkeypatch, solver)
    capture = recorder.capture
    hz = int(os.environ["SENSETWIN_TIMESTEP_HZ"])

    def record(contacts, before, dt, **kwargs):
        capture(contacts, before, dt, **kwargs)
        assert np.float32(dt) == np.float32(1 / hz)
        settings = _settings(solver, dt)
        if not samples:
            print("Settings", json.dumps(settings))
        samples.append(_sample(solver, contacts, dt))
        if len(samples) == 7 * hz // 6000:
            print("Controls", sorted(commands))
            raise _Captured

    monkeypatch.setattr(recorder, "capture", record)


def _report(samples, factor):
    values = {k: np.array([s[k] for s in samples]) for k in samples[0]}
    tangent = values["tangent"]
    normal = values["normal"]
    assert np.isfinite(tangent).all()
    assert normal.sum() < 0
    for key in ("normal", "tangent", "frozen"):
        bins = values[key].reshape(7, factor).sum(axis=1)
        print(key, "J", bins.tolist(), "total", bins.sum())
    print("Positive steps", np.sum(tangent > 0), "max J", tangent.max())
    print("Tangential steps", tangent.tolist())
    print("Ratio to normal", tangent.sum() / abs(normal.sum()))
    print("Counts", values["count"].tolist())
    print("Reversals", values["reversals"].tolist())
    print("Peak slip m/s", values["speed"].max())
    print("Normal impulse Ns", values["impulse"].sum())
    print("Peak generalized impulse residual", np.nanmax(values["residual"]))
    print("Iterations", values["iterations"].tolist())


@pytest.mark.skipif(
    "SENSETWIN_TIMESTEP_HZ" not in os.environ,
    reason="requires Collide assets and CUDA",
)
def test_timestep(monkeypatch, tmp_path):
    hz = int(os.environ["SENSETWIN_TIMESTEP_HZ"])
    assert hz in (6000, 12000, 24000)
    samples = []
    _collide(monkeypatch, tmp_path, samples, _observe, hz // 6000)
    _report(samples, hz // 6000)
