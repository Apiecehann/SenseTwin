"""Time refinement of the shared A05 seed 42 graph at fixed receiver rate."""

from copy import deepcopy
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render import response_session
from .benchmark_graph_a05 import drive, require
from .graph_reference import SR, pressure, releases, totals


def stretch(wire, k):
    return replace(
        wire, kg_per_m=wire.kg_per_m*k*k,
        relaxation_s=wire.relaxation_s*k, decay_per_s=wire.decay_per_s/k,
        bridge=wire.bridge/k,
    )


def scaled_session(model, tip, k):
    box = model.body
    pick = model.pick
    load, = deepcopy(model.cavities)
    load.state.modes.omega /= k
    scaled = replace(
        model, strings=tuple(stretch(w, k) for w in model.strings),
        body=replace(box, omega=box.omega/k, decay_per_s=box.decay_per_s/k),
        pick=replace(pick, slip_m_s=pick.slip_m_s/k,
                     damping_s_m=pick.damping_s_m*k),
        cavities=(replace(load, trace=load.trace/k),),
        outward_trace=model.outward_trace/k,
    )
    outside, taps = response_session.calibrate(
        model.exterior, model.distances_m, scaled.outward_trace,
    )
    outside.state._w[:] /= k
    outside.state._d[:] /= k
    with patch.object(response_session, "calibrate",
                      return_value=(outside, taps)):
        session = scaled.recorder(tip).enable_response()
    return session, taps[0]


def interpolate(path, k):
    # Keep all archived sample endpoints bit exact.
    fraction = np.arange(1, k+1)[None, :, None]/k
    x = path[:-1, None, :] + fraction*np.diff(path, axis=0)[:, None, :]
    x[:, -1] = path[1:]
    return x.reshape(-1, path.shape[1])


def condense(block, k):
    rows = block.intervals.rows
    values = rows[:, [-7, 0, 1, 2, -4, -1]]
    aggregate = values.reshape(-1, k, 6).sum(axis=1)
    aggregate[:, 1:4] /= k
    return np.column_stack((block.pressure_pa[::k], aggregate))


def receive(speed, taps):
    delay = int(taps[0])
    result = np.zeros_like(speed)
    for j in reversed(range(5)):
        start = delay+j
        result[start:] += speed[:-start]*taps[1+j]
    return result


def independent(block, motion, steps):
    rows = block.intervals.rows
    dx = np.diff(steps, axis=0, prepend=motion[None])
    count = steps.shape[1]-3
    pick = np.sum(rows[:, :3]*dx[:, -3:])
    shaft = np.sum(rows[:, 3:3+count]*dx[:, :count])
    return replace(
        block.audit(), contact_j=pick, actuator_j=shaft,
        dissipated_j=np.sum(rows[:, -5:-3]),
        losses_valid=np.all(rows[:, -5:-3] >= 0.),
    )


def trajectory(tip, nuts, tips):
    return np.vstack((np.r_[np.zeros(nuts.shape[1]), tip],
                      np.column_stack((nuts, tips))))


def grid(data, k):
    model, tip, nuts, tips = data[:4]
    session, taps = scaled_session(model, tip, k)
    motion = trajectory(tip, nuts, tips)
    frames = []
    peak = 0.
    for i in range(0, len(tips), 4800):
        steps = interpolate(motion[i:i+4801], k)
        block = session.render(i*k, steps[:, :-3], steps[:, -3:])
        audit = independent(block, motion[i], steps)
        require(audit.balanced, f"failed audit at {i} for k={k}")
        peak = max(peak, abs(audit.residual_j))
        frames.append(condense(block, k))
    signal = np.vstack(frames)
    pa = receive(signal[:, -1], taps)
    verify_receiver(k, pa, signal)
    signal[:, 0] = pa
    require(len(frames) == 220, "wrong block count")
    print(json.dumps(dict(hz=k*SR, peak_j=peak, blocks=len(frames))))
    return signal


def verify_receiver(k, pa, signal):
    if k == 1:
        np.testing.assert_array_equal(pa, signal[:, 0])


def check_frames(data, coarse):
    model, tip, nuts, tips = data[:4]
    session = model.recorder(tip)
    motion = trajectory(tip, nuts, tips)
    width = SR//30
    residual = []
    for i in range(0, len(tips), width):
        span = slice(i, i+width)
        block = session.render(i, nuts[span], tips[span])
        audit = independent(block, motion[i], motion[i+1:i+1+width])
        residual.append(audit.residual_j)
        np.testing.assert_array_equal(block.pressure_pa[:, 0], coarse[span, 0])
    peak = np.max(abs(np.cumsum(residual)))
    print(json.dumps(dict(frames=len(residual), cumulative_peak_j=peak)))
    require(peak < 1e-10, "cumulative energy drift")


def compare(signal, fine, fraction):
    expected = releases(fine)
    actual = releases(signal)
    require(len(actual) == len(expected) == 4, "wrong release count")
    reference = totals(fine)[:, 0]
    require(np.all(abs(reference) > 1e-13), "undefined work comparison")
    work = abs(totals(signal)[:, 0]/reference-1)
    result = pressure(signal[:, 0], fine[:, 0], expected)
    passed = all((
        np.array_equal(actual, expected),
        result["relative_l2"] <= fraction*.001,
        max(map(abs, result["phase_delta_rad"])) <= fraction*.001,
        max(work) <= fraction*.00001,
    ))
    print(json.dumps(dict(
        pressure=result, release_samples=actual.tolist(),
        release_deltas=(actual-expected).tolist(),
        pick_work_j=reference.tolist(), work_relative=work.tolist(),
        budget_fraction=fraction, passed=passed,
    ), allow_nan=False))
    return passed


def main():
    data = drive(True)
    coarse, medium, high, fine = (grid(data, k) for k in (1, 4, 8, 16))
    check_frames(data, coarse)
    checks = (
        compare(medium, high, .1),
        compare(high, fine, .1),
        compare(coarse, fine, 1.),
    )
    require(all(checks), "failed A05 time convergence or production gate")


if __name__ == "__main__":
    main()
