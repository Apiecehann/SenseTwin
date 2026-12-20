"""The expert uses geometric crossings independently of acoustics."""

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.aud05_motion import loaded, turn
from sensetwin.envs.sim2real_bench.aud05_sensing import (
    LINE_DENSITY,
    SCALE,
    TENSION_PER_RAD,
    check,
    crosses,
    record,
)
from sensetwin.envs.sim2real_bench.aud05_sequence import sequence
from sensetwin.envs.sim2real_bench.aud05_tuning import tuning


def test_crossing():
    a = np.array([0.02, -0.072, 0.065])
    b = np.array([0.01, -0.072, 0.065])
    assert crosses(a, b)
    assert crosses(b, a)
    assert not crosses(a, a)
    assert not crosses(a + 0.01, b + 0.01)


def test_sequence():
    c = SimpleNamespace(device="cpu", wrist_angle=0.44)
    w = sequence(c, None, None, turn).wps
    assert len(w) == 13
    assert {step.left_grip for step in w} == {0.0116}
    assert all(w[i].on_enter is turn for i in (5, 7, 9))
    assert w[10].name == "pluck_4"
    assert w[-1].name == "retract"
    assert tuning().check_success is check


def test_score():
    c = SimpleNamespace(
        plucks=[],
        pluck_phases=set(),
        target_hz=440.0,
        bearing_hz=435.0,
        frame_margin={"ukulele": 41.0},
        clutch_strokes=1,
        initial_cents=-20.0,
        gear_parked=True,
        wrist_angle=0.0,
    )
    stops = []
    for i, q in enumerate((0.0, 0.1, 0.2, 0.3)):
        c.time_s = i
        c.phase = f"pluck_{i + 1}"
        record(c, q, stops.append)
        turn(c, lambda: q, stops.append, lambda *_: None)
        if i == 0:
            delta = (2 * SCALE) ** 2 * LINE_DENSITY * (440**2 - 435**2)
            assert c.turn_stop[0] == pytest.approx(
                delta / (3 * TENSION_PER_RAD)
            )
        c.bearing_hz = 440.0
    c.phase = "retract"
    assert check(c)[0]
    c.bearing_hz = 439.0
    assert not check(c)[0]


def test_node_frame():
    from sensetwin.envs.sim2real_bench.aud05_sensing import node_frame

    point, basis = node_frame(0.233 / 0.337)
    assert point[1] == pytest.approx(-0.072)
    assert 0.015 < point[0] < 0.0174
    assert np.linalg.det(basis) == pytest.approx(1)


def test_grip_requires_current_load():
    c = SimpleNamespace(pair_forces={}, pad_seen={"left", "right"})
    assert not loaded(c)
    c.pair_forces["peg_left"] = 0.05
    assert not loaded(c)
    c.pair_forces["peg_right"] = 0.05
    assert loaded(c)
    c.pair_forces["peg_left"] = 0.0
    assert not loaded(c)


@pytest.mark.parametrize("hz,direction", [(445, -1), (435, 1)])
def test_staged_correction(hz, direction):
    c = SimpleNamespace(
        plucks=[dict(shaft_rad=0.4, f0_hz=hz)], target_hz=440, gear_parked=True
    )
    turn(c, lambda: 0.4, None, lambda *_: None)
    stop, sign = c.turn_stop
    assert sign == direction
    assert direction * (c.wrist_angle - stop) > 0
    delta = (2 * SCALE) ** 2 * LINE_DENSITY * (440**2 - hz**2)
    assert stop == pytest.approx(0.4 + delta / (3 * TENSION_PER_RAD))


def test_active_shell_fits_grip(monkeypatch):
    from sensetwin.envs.sim2real_bench import aud05_instrument as model

    monkeypatch.setattr(model, "surface", lambda *args, **kw: None)
    pts = model.button_shell(None, "test", (0, 0, 0), None, slim=True)
    half = np.array(model.GRIP_SIZE) / 2
    np.testing.assert_allclose(np.min(pts, axis=0), -half)
    np.testing.assert_allclose(np.max(pts, axis=0), half)


def test_neighbor_shell_matches_grip(monkeypatch):
    from sensetwin.envs.sim2real_bench import aud05_instrument as model

    shapes = []

    def capture(a, n, p, *x, **k):
        shapes.append(p)

    monkeypatch.setattr(model, "surface", capture)
    monkeypatch.setattr(model, "convex", capture)
    model.idle_button(None, "E", 1, 0.253, None)
    visual, collision = shapes
    np.testing.assert_allclose(visual, collision)
    np.testing.assert_allclose(np.ptp(visual, axis=0), model.GRIP_SIZE)


def test_regrip_at_parked_angle():
    c = SimpleNamespace(device="cpu", wrist_angle=0.44)
    w = sequence(c, None, None, turn).wps
    for i in (5, 7, 9):
        c.clutched = True
        assert w[i].right_grip(c) == w[i - 1].right_grip
        c.clutched = False
        assert w[i].right_grip(c) > w[i + 1].right_grip


def test_centering_corrects_only_along_jaws():
    import torch

    from sensetwin.envs.sim2real_bench import aud05_sequence as seq

    arm = SimpleNamespace(hand_rot=lambda: torch.eye(3)[None])
    c = SimpleNamespace(
        servo=SimpleNamespace(right=arm),
        wrist_angle=0.0,
        command_angle=0.0,
        jaw_trim=0.0,
    )
    error = np.array([0.002, -0.0003, 0.001])
    arm.tool_pos = lambda: torch.tensor(seq.PEG_TARGET + error)[None]
    delta = seq.centered(c) - seq.PEG_TARGET
    assert 0 < delta[1] < -error[1]
    np.testing.assert_array_equal(delta[[0, 2]], [0, 0])
