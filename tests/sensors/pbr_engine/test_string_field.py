"""Distributed pluck, tuning and shared-bridge release from preload."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import contact_field as cf
from sensetwin.sensors.audio.pbr_engine.physics.continuous_string import (
    Accuracy, Drive, Fields, Joint, Material, Opening, Resolution, Strip,
    Unresolved, balance, candidate, compare, refine_joint,
)

from tests.sensors.pbr_engine.string_reference_case import (
    EA, EI, K, L, M, MU, T,
)
from tests.sensors.pbr_engine.string_reference_metrics import LIMITS as PINNED
from tests.sensors.pbr_engine.test_string_field_reference import (
    FRICTION, PICK, PLUCK, SPEED, STIFFNESS, TAKEUP, TILT, TIMES, TRAVEL,
    WIDTH, chain,
)

LIMITS = dict(PINNED, velocity_m_s=1e-3, displacement_m=1e-6,
              event_s=1e-9, heat_j=1e-13, storage_j=1e-13, modal_j=1e-13,
              port_j=1e-13, interface_j=1e-13)
MATERIAL = Material(L, MU, T, EA, EI, M, K, 0.)
LAW = cf.Law(STIFFNESS, STIFFNESS, FRICTION[:, 0])
FRAME = np.eye(3)[:, [0, 2, 1]]*[1., -1., 1.]
STRIP = Strip(((L-WIDTH)/2, (L+WIDTH)/2, 0., WIDTH), FRAME, slope=TILT)
INITIAL = Resolution(128, Accuracy(1, 3, 1e-14), 1)


def drive(t):
    return Drive(PICK+t[:, None]*SPEED, np.broadcast_to(SPEED, (len(t), 3)),
                 TRAVEL+t*TAKEUP, t*0+TAKEUP, t*0)


def setup(config):
    fields = Fields(MATERIAL, 2, config.modes)
    rule = cf.Accuracy(absolute=1e-10, energy_j=1e-14, seed=config.seed,
                       moment_order=config.solve.order-1)
    start = Opening.rest(0., fields, cf.ContactField(LAW, rule))
    fields.parts(start.q)[0, 1, 0] = PLUCK
    return fields, start


def run(config, dynamic):
    fields, start = setup(config)
    return candidate(fields, STRIP, drive, config.solve, dynamic,
                     start, TIMES)


def assert_gates(metrics):
    failed = {k: x for k, x in metrics.items() if not x <= LIMITS[k]}
    assert not failed


@pytest.fixture(scope="module")
def reference():
    fine = chain(5200, 128, 64)
    for case in ((2600, 128, 64), (5200, 64, 64), (5200, 128, 32)):
        assert_gates(compare(chain(*case), fine))
    return fine


@pytest.mark.parametrize("dynamic", [False, True])
def test_release(dynamic, reference):
    replay = partial(run, dynamic=dynamic)
    result, attempts = refine_joint(replay, INITIAL, 1, 2, TIMES, LIMITS)
    delta = compare(result, reference)
    print(dynamic, delta, balance(result), flush=True)
    assert len(attempts) == 1
    assert_gates(delta)
    assert np.all(np.diff(np.ravel(result["events"])) < 0)
    assert result["heat"][-1] > 0
    assert result["storage"][-1] == 0
    assert result["nut_work"][-1] > 0
    assert result["pick_work"][-1] < 0
    assert result["second_energy"][-1] > result["second_energy"][0]


def test_rollback_and_continuation():
    config = replace(INITIAL, modes=16)
    fields, start = setup(config)
    args = fields, STRIP, drive, config.solve, False
    split = candidate(*args, start, TIMES[:3])
    loaded = split["end"]
    assert split["storage"][-1] > 0
    fail = replace(config.solve, iterations=1, tolerance=1e-25)
    with pytest.raises(Unresolved, match="iterations=1"):
        candidate(fields, STRIP, drive, fail, False, loaded, TIMES[2:])
    retry = candidate(*args, loaded, TIMES[2:])
    whole = candidate(*args, start, TIMES)
    np.testing.assert_array_equal(retry["history"], whole["history"][2:])
    np.testing.assert_array_equal(retry["storage"], whole["storage"][2:])
    np.testing.assert_array_equal(retry["events"], whole["events"])
    for name in ("pick_work", "nut_work", "heat", "modal"):
        expected = whole[name][2:]-whole[name][2]
        np.testing.assert_allclose(retry[name], expected, atol=1e-18)


def test_closed_feedback_and_sliding():
    config = replace(INITIAL, modes=16)
    fields, start = setup(config)
    joint = Joint(fields, STRIP, drive, config.solve, True, start, TIMES[1])
    onset = joint.segment(start, TIMES[1])
    assert not any(any(n.sliding) for n in onset.result.nodes)
    sliding = joint.segment(onset.end, TIMES[3])
    assert any(any(n.sliding) for n in sliding.result.nodes)
    assert sliding.result.heat_j > 0
    assert np.linalg.norm(fields.parts(sliding.end.v)[0, 2]) > 0
    assert abs(sliding.result.modal_j-sliding.port_j) < 1e-13
    assert abs(sliding.result.residual_j) < 1e-13


def test_strict_failure():
    bad = Resolution(4, Accuracy(1, 2, 1e-22, 1), 1)
    with pytest.raises(Unresolved, match="iterations=1") as stopped:
        refine_joint(partial(run, dynamic=True), bad, 1, 2, TIMES, LIMITS)
    assert "history" not in str(stopped.value)
    assert "pressure" not in str(stopped.value)
    assert "Resolution" in str(stopped.value)


def test_wrong_force_projection_order():
    fields, start = setup(INITIAL)
    order = replace(INITIAL.solve, order=INITIAL.solve.order+1)
    with pytest.raises(ValueError, match="moment order"):
        candidate(fields, STRIP, drive, order, False, start, TIMES[:2])


def test_refinement_rejects_unresolved_work():
    settings = Resolution(4, Accuracy(1, 2, 1e-14), 1)
    limits = dict(LIMITS, nut_work_rel=1e-25)
    replay = partial(run, dynamic=False)
    with pytest.raises(Unresolved, match="failed") as stopped:
        refine_joint(replay, settings, 1, 2, TIMES, limits)
    assert "nut_work_rel" in str(stopped.value)
    assert "Opening" not in str(stopped.value)
