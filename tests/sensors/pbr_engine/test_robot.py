"""Synthetic SI benchmark. No measured robot data."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.point_binding import BoundPoint
from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston
from sensetwin.sensors.audio.pbr_engine.physics.exterior_fit import (
    ExteriorState, LossSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.robot import (
    Infeasible, Posture, Reaction, Robot, Work,
)
from sensetwin.sensors.audio.pbr_engine.physics.robot_drive import (
    Calibration, Device, Motor, Sample,
)

DT = 1 / 48000
AXIS = (1., 0., 0.)
DEVICE = Device("fixture", 1, "clamp", "synthetic", 2, 15, .1, 8, .25, 0)
HIT = Reaction(
    BoundPoint(0, 0, (91, 92), (1, 9), (-.01, 0, 0, 0), None, "active"),
    (.02, 0., 0.), (0., 0., 0.), Work(.001, 0.),
)


def robot(angle=0., benchmark=True):
    axes = np.tile(AXIS, (4, 1))
    axes[1] = [np.cos(angle), np.sin(angle), 0.]
    chain = Posture(0, "fixture", (1, 2, 3, 4), f"angle {angle}",
                    "clamp", "fixture",
                    axes, np.ones(4), np.full(4, 1e6), np.full(4, 10.),
                    np.array([[0., 0., 0., 1.]]))
    field = piston(np.linspace(100, 1500, 16), .05, [1.])
    loss = LossSource("structural", "fixture", False)
    return Robot(chain, ExteriorState(field, [loss]), benchmark=benchmark)


def sample(t, hz=20):
    rate = 2 * np.pi * hz
    return Sample(DEVICE, True, rate, rate * t, 800, 1600 * np.pi * t,
                  3., .2, 1., 12.)


@lru_cache
def fit():
    t = np.arange(4800) * DT
    y = (9 * np.cos(160 * np.pi * t) + 2.4 * np.cos(1600 * np.pi * t)
         + 30 * np.cos(600 * np.pi * t) + 48 * np.cos(120 * np.pi * t))
    return Calibration.identify("synthetic", map(sample, t), y,
                                synthetic=True)


def motor(hz=0):
    return Motor(sample(0, hz), fit(), AXIS, .1)


def test_reversal_posture_and_remote_radiation():
    state, reverse, bent = robot(), robot(), robot(1.)
    point = replace(HIT.point, shapes=(92, 91), bodies=(9, 1))
    swap = replace(HIT, point=point, normal_ns=(-.02, 0., 0.))
    step = state.advance(DT, [HIT])
    assert step.pairs_j == reverse.advance(DT, [swap]).pairs_j
    bent.advance(DT, [HIT])
    loss = step.loss_j
    for _ in range(400):
        loss += state.advance(DT).loss_j
        reverse.advance(DT)
        bent.advance(DT)
    np.testing.assert_array_equal(state.v, reverse.v)
    assert state.air.radiated_j > bent.air.radiated_j > 0
    total = state.stored_j + state.air.radiated_j + loss
    input_j = step.pairs_j[HIT.point.interaction].normal_j
    assert total == pytest.approx(input_j, rel=1e-10)


def test_active_passive_joint_work_and_rollback():
    state = robot()
    point = replace(HIT.point, signed_work_j=(1., 0., 0., 0.))
    reaction = replace(HIT, point=point, other_j=Work(.01, 0.))
    expected = robot().advance(DT, [HIT])
    assert robot().advance(DT, [reaction]).pairs_j == expected.pairs_j
    with pytest.raises(Infeasible):
        state.advance(DT, [HIT], [replace(motor(), available_j=0.)])
    assert state.stored_j == 0.
    step = state.advance(DT, [HIT], [motor()])
    contact = step.pairs_j[HIT.point.interaction].normal_j
    active = sum(step.drives_j[1])
    assert active > 0 and contact > 0
    total = state.stored_j + step.radiated_j + step.loss_j
    assert total == pytest.approx(active + contact, rel=1e-12)


def test_reaction_and_motor_audit_are_independent():
    state = robot()
    control = robot()
    unknown = replace(HIT, point=replace(HIT.point, signed_work_j=None))
    drive = motor(20.)
    observed = state.advance(DT, [unknown], [drive])
    audit = observed.audit()
    speed = observed.body_m_s
    reaction = speed[0] * HIT.normal_ns[0]
    motor_work = DT * (speed[1] - speed[2]) * (9 + 2.4 + 30 + 48)
    assert audit.contact_j == pytest.approx(reaction)
    assert audit.actuator_j == pytest.approx(motor_work)
    assert audit.balanced
    assert not replace(audit, actuator_j=0.).balanced
    control.advance(DT, [HIT], [drive])
    reverse = replace(HIT, normal_ns=(-.005, 0., 0.))
    returned = state.advance(DT, [reverse]).audit()
    control.advance(DT, [reverse])
    assert returned.opening_j == audit.closing_j
    assert returned.contact_j < 0
    assert returned.balanced
    np.testing.assert_array_equal(state.v, control.v)
    np.testing.assert_array_equal(state.q, control.q)
    assert state.stored_j == control.stored_j
    assert state.air.radiated_j == control.air.radiated_j


def test_hold_and_power_off():
    state = robot()
    drive = motor()
    off = replace(drive.sample, powered=False, carrier_hz=0,
                  current_a=0., ripple_a=0.)
    state.advance(DT, motors=[replace(drive, sample=off)])
    assert state.stored_j == 0
    magnetic, pwm, gear, race = state.advance(DT, motors=[drive]).drives_j[1]
    assert pwm > 0
    assert magnetic == gear == race == 0
    state.advance(DT)
    assert state.stored_j > 0


def test_speed_ramp_replay_and_unique_sources():
    left, right = robot(), robot()
    phase = 0.
    drive = motor()
    with pytest.raises(ValueError, match="duplicate motor"):
        left.advance(DT, motors=[drive, drive])
    total = 0.
    for i in range(256):
        reading = sample(i * DT, i / 8)
        reading = replace(reading, rotor_rad=phase)
        phase += reading.speed_rad_s * DT
        motor_i = replace(drive, sample=reading)
        step = left.advance(DT, motors=[motor_i])
        replay = right.advance(DT, motors=[motor_i])
        np.testing.assert_array_equal(step.surface_m_s, replay.surface_m_s)
        total += sum(step.drives_j[1]) - step.loss_j - step.radiated_j
    assert left.stored_j == pytest.approx(total, rel=1e-10)
    assert left.air.radiated_j > 0


@pytest.mark.parametrize("hz", [20, 40])
def test_orders_and_load(hz):
    cal = fit()
    assert cal.rms_error_n < 1e-10
    forces = [cal.forces(sample(i * DT, hz), DT) for i in range(4800)]
    peaks = abs(np.fft.rfft(forces, axis=0)).argmax(axis=0) * 10
    np.testing.assert_array_equal(peaks, [4 * hz, 800, 15 * hz, 3 * hz])
    loaded = replace(sample(0, hz), torque_nm=2., radial_n=24.)
    np.testing.assert_allclose(cal.forces(loaded, DT), [9, 2.4, 60, 96])


def test_missing_evidence():
    wrong = replace(sample(0), device=replace(DEVICE, serial="foreign"))
    with pytest.raises(ValueError, match="wrong robot"):
        robot().advance(DT, motors=[replace(motor(), sample=wrong)])
    mount = replace(sample(0), device=replace(DEVICE, mount="hanging"))
    with pytest.raises(ValueError, match="mount mismatch"):
        robot().advance(DT, motors=[replace(motor(), sample=mount)])
    with pytest.raises(ValueError, match="synthetic"):
        robot(benchmark=False).advance(DT, motors=[motor()])
    with pytest.raises(ValueError, match="missing fit"):
        robot().advance(DT, motors=[replace(motor(), calibration=None)])
    with pytest.raises(ValueError, match="device mismatch"):
        fit().forces(replace(sample(0), device=replace(DEVICE, serial="b")),
                     DT)
    with pytest.raises(ValueError, match="ambiguous"):
        Calibration.identify("fixture", [sample(0)] * 8, [1.] * 8,
                             synthetic=True)
    with pytest.raises(ValueError, match="duplicate interaction"):
        robot().advance(DT, [HIT, HIT])
