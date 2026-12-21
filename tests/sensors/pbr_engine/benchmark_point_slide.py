"""Run python -m tests.sensors.pbr_engine.benchmark_point_slide.

Time a synthetic V3 interval with one bilateral sliding point per substep.
The joined assembly exercises friction modes. Separate banks exercise
normal transmission. Both include mapping and stationary stereo readout.
Scene preparation, binding and output checks stay outside the timer.
"""

from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_point_binding import bind_window
from sensetwin.sensors.audio.automatic_contact_point_stream import (
    render_point_interval,
)
from sensetwin.sensors.audio.automatic_contact_solve import seal
from sensetwin.sensors.audio.pbr_engine.physics.group import compile_group_plan
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from .benchmark_collide_replay import Signal

STEPS = 200
WIDTH = 8
SPEED = .5
REPEATS = 5


def capture():
    from test_point_recovery import _batch

    raw = _batch(0, 0, STEPS * WIDTH, "valid")
    data = raw.contact_points
    for key, values in data.items():
        if len(values) == 1:
            data[key] = np.repeat(values, STEPS, axis=0)
    index = np.arange(STEPS, dtype=np.int32)
    dt = raw.duration_s / STEPS
    data["sequence"][:] = STEPS
    data["substep_index"][:] = index
    data["substep_time_s"][:] = (index + 1) * dt
    data["duration_s"][:] = dt
    data["relative_velocity_m_s"][:] = (SPEED, 0., 0.)
    data["post_relative_velocity_m_s"][:] = (SPEED, 0., 0.)
    data["torque_on_body0_contact_nm"][:] = (.001, -.002, .003)
    x = index * dt * SPEED
    data["pose0"][:, 0] = x
    data["body_pose_pre"][:, 0, 0] = x
    data["point0_local_m"][:, 0] = -x
    seal(data)
    return replace(raw, capture_sequence=STEPS)


def observation(scene):
    from test_point_stream import _observation
    from test_point_trial import _data, _row

    obs = _observation(scene, _data())
    prior, = obs.point_bindings
    raw = capture()
    row = replace(_row(), sample_time_s=0., start_s=0., end_s=raw.time_s,
                  slip_speed_m_s=SPEED, slip_distance_m=SPEED * raw.time_s,
                  power_w=SPEED, normal_load_n=1., shape_pairs=((0, 1),),
                  tangential_force_world_n=(-1., 0., 0.))
    binding, = bind_window((raw,), (row,), {"point_stream": 3})
    obs.point_bindings = (replace(binding, context=prior.context),)
    return obs


def fixtures():
    from test_native_parity import _library
    from test_point_readout import _mics
    from test_point_trial import scene

    with pytest.MonkeyPatch.context() as patch:
        joined = scene.__wrapped__(patch)
        members = joined.plan.groups[0].group.members
        separate = replace(joined, plan=compile_group_plan(members, ()))
    batch = NativeBatch(_library())
    obs = observation(joined)
    return (batch, obs, {0: _mics(joined)}), (
        batch, obs, {0: _mics(separate)})


def held(normals, index, loads):
    return loads


def measure(args, reconstruct):
    start = perf_counter()
    steps = render_point_interval(*args, reconstruct=reconstruct)
    elapsed = perf_counter() - start
    pressure = Signal()
    for step in steps:
        pressure.rows(step.verified.pressure)
    if pressure.values != 2 * STEPS * WIDTH or not pressure.peak:
        raise ValueError("missing stereo pressure")
    return elapsed, pressure.report(), steps


def transmitted(step, drive):
    report = step.measurement.transmission
    if report is None or not report.loss_j > 0:
        raise ValueError("missing interbank transmission")
    return drive.normal


def check_step(active, baseline, channel):
    variation = 0.
    for key, sources in active.drives.items():
        drive, = sources.values()
        ref, = baseline.drives[key].values()
        force = channel(active, drive)
        variation = max(variation, np.ptp(force, axis=1).max())
        np.testing.assert_allclose(np.mean(drive, axis=-1),
                                   np.mean(ref, axis=-1), atol=1.e-13)
    if not variation > 0.:
        raise ValueError("expected reconstructed force variation")


def repeat(args, expected, mode):
    elapsed, report, _ = measure(args, mode)
    if report != expected:
        raise ValueError("nonrepeatable pressure")
    return elapsed


def warmup(args, channel):
    _, active, steps = measure(args, None)
    _, baseline, fixed = measure(args, held)
    for a, b in zip(steps, fixed, strict=True):
        check_step(a.verified, b.verified, channel)
    if active == baseline:
        raise ValueError("unchanged slide pressure")
    return active, baseline, len(steps)


def run(args, channel):
    active, baseline, count = warmup(args, channel)
    times, control = [], []
    for _ in range(REPEATS):
        times.append(repeat(args, active, None))
        control.append(repeat(args, baseline, held))
    return dict(steps=count, samples_per_step=WIDTH, speed_m_s=SPEED,
                repeats=REPEATS, active_median_s=median(times),
                held_median_s=median(control), active_pressure=active,
                held_pressure=baseline)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    joined, separate = fixtures()
    print(json.dumps(dict(joined=run(joined, lambda _, d: d.friction),
                          separate=run(separate, transmitted))))
