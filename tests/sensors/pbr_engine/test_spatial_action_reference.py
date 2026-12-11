"""Independent statics, modal-movement and acoustic checks for stage 3."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    STANDARD_GRAVITY, SR,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.group import compile_group_plan
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)
from test_spatial_action_fixture import (
    A_MASS_KG, A_WEIGHT_MOMENT_NM, CONTACT_HALF_SPAN_M, ECCENTRIC_M,
    GRIP_MU, GRIP_NORMAL_N, LIFT_M, TOTAL_WEIGHT_N, _hold_and_supports,
    _internal_preloads, _objects_at, _support_preloads, expected_contact_loads,
    expected_grip_wrench, scenario,
)


def test_eccentric_contact_loads_close_force_and_moment():
    first, second = expected_contact_loads()
    left = ECCENTRIC_M-CONTACT_HALF_SPAN_M
    right = ECCENTRIC_M+CONTACT_HALF_SPAN_M
    assert first+second == pytest.approx(A_MASS_KG*STANDARD_GRAVITY)
    assert first*left+second*right == pytest.approx(A_WEIGHT_MOMENT_NM)
    assert first > 0.0 and second > 0.0


def test_two_grips_share_weight_and_have_friction_reserve():
    for z_m in (0.0, LIFT_M):
        forces, moments = [], []
        for side in (-1, 1):
            force, moment, margin = expected_grip_wrench(z_m, side)
            assert margin == pytest.approx(
                GRIP_MU*GRIP_NORMAL_N-TOTAL_WEIGHT_N/2)
            assert margin > 0.0
            forces.append(force)
            moments.append(moment)
        np.testing.assert_allclose(
            np.sum(forces, axis=0), (0, 0, TOTAL_WEIGHT_N))
        np.testing.assert_allclose(
            np.sum(moments, axis=0), (0, -A_WEIGHT_MOMENT_NM, 0))


def _grip_preloads(observation):
    return tuple(item for item in observation.group_support_preloads
                 if "grip" in item.port)


def test_measured_grip_wrenches_match_the_independent_calculation(scenario):
    for preload in _grip_preloads(scenario.observation):
        side = -1 if "left" in preload.port else 1
        z_m = preload.position_m[2]
        force, torque, _ = expected_grip_wrench(z_m, side)
        assert preload.force_n == pytest.approx(force)
        assert preload.torque_nm == pytest.approx(torque)


def test_side_grips_move_the_b_modal_spectrum():
    objects = _objects_at(2)
    holds, supports = _hold_and_supports()
    preloads = _internal_preloads(2)
    support_preloads = _support_preloads(2)
    grips = tuple(item for item in supports if "grip" in item.port)
    free = compile_group_plan(
        objects, holds, preloads=preloads, auto_measured=True)
    gripped = compile_group_plan(
        objects, holds, preloads=preloads, supports=grips,
        support_preloads=support_preloads, auto_measured=True)

    def b_modes(plan):
        bank = plan.groups[0].compiled.bank
        return np.asarray([
            frequency for frequency, label in zip(
                bank.frequency_hz, bank.labels)
            if label.startswith("B.block:")
        ])

    before, after = b_modes(free), b_modes(gripped)
    assert before.size and after.size
    nearest = np.asarray([np.min(np.abs(before-value)) for value in after])
    assert float(np.max(nearest)) > 1.0


def test_single_mode_acoustic_canary_matches_analytic_convolution():
    frequency, rt60, mass = 700.0, 0.10, 1.0
    gain, energy, tau = 1.0+0.2j, 1.0e-4, 0.0003
    bank = ModalBank(
        np.array([frequency]), np.array([rt60]), np.array([mass]),
        np.array([gain]), np.ones((1, 1)), ("mode",), np.array([0.01]),
    )
    event = SimpleNamespace(
        time_s=0.0, energy_j=energy, v_impact_m_s=1.0, tau_c_s=tau)
    material = resolve_si_material("hardwood")
    count = 4800
    actual = RigidPulseMixin._render_modal_impacts(
        bank, [event], count, 1.0, material, material, include_direct=False)
    width = max(2, math.ceil(tau*SR))
    pulse = np.sin(math.pi*(np.arange(width)+0.5)/width)
    pulse /= pulse.sum()
    time = np.arange(count)/SR
    gamma = math.log(1000.0)/rt60
    omega = 2.0*math.pi*frequency
    ratio = gamma/omega
    envelope = np.exp(-gamma*time)
    velocity = envelope*(np.cos(omega*time)-ratio*np.sin(omega*time))
    acceleration = envelope*(-2.0*ratio*np.cos(omega*time)
                            - (1.0-ratio**2)*np.sin(omega*time))
    response = gain.real*velocity+gain.imag*acceleration
    expected = math.sqrt(2.0*energy)*np.convolve(response, pulse)[:count]
    expected *= GLOBAL_MIC_GAIN
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-15)
