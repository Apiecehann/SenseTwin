"""The expert uses geometric crossings independently of acoustics."""

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.aud05_motion import turn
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
    c = SimpleNamespace(
        device="cpu", target_hz=440.0, plucks=[dict(f0_hz=435.0)]
    )
    w = sequence(c, None, None, None, turn).wps
    assert len(w) == 13
    w[4].on_exit(c)
    assert w[5].on_enter is turn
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
            assert c.turn_stop[0] == pytest.approx(delta / TENSION_PER_RAD)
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
