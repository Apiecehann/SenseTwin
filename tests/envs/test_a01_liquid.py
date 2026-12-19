"""A01 volume, free-flight, feedback and evidence invariants."""

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.envs.sim2real_bench import aud01_pbf as pbf
from sensetwin.envs.sim2real_bench.aud01_boundary import (
    COUNT,
    TOTAL_ML,
    VOLUME,
)
from sensetwin.envs.sim2real_bench.aud01_liquid import Liquid, Volumes
from sensetwin.envs.sim2real_bench.aud01_motion import tilt

POSE = np.array([0.47, -0.11, 0.001, 0.0, 0.0, 0.0, 1.0])
CUP = np.array([0.48, 0.09, 0.0])


@pytest.mark.parametrize("fill", [0.0, 2.88, 5.76])
def test_initial_bores(fill):
    water = Liquid("cpu", POSE, CUP, fill)
    v = water.latest
    assert abs(v.cup_ml - fill) <= VOLUME / 2
    assert v.outside_ml == 0
    assert v.cup_ml + v.kettle_ml == TOTAL_ML


def test_open_rim_and_free_flight():
    points = [
        [0.0, 0.0, 9.45],
        [0.0, 4.9, 9.8],
        [3.4, 0.0, 4.0],
        [0.0, 20.0, 12.0],
    ]
    speed = [
        [0.0, 0.0, 100.0],
        [30.0, 50.0, -30.0],
        [300.0, 0.0, 0.0],
        [0.0, 0.0, -200.0],
    ]
    with wp.ScopedDevice("cpu"):
        x = wp.array(points, dtype=wp.vec3)
        v = wp.array(speed, dtype=wp.vec3)
        mug = wp.vec3(0.0, 20.0, 0.0)
        pose = wp.transform_identity()
        wp.launch(
            pbf.predict,
            4,
            inputs=[
                x,
                v,
                wp.empty_like(x),
                pose,
                pose,
                mug,
                1 / 720,
                None,
                None,
            ],
        )
        y = x.numpy()
    assert y[0, 2] > 9.5
    np.testing.assert_allclose(
        y[1, :2], [30 / 720, 4.9 + 50 / 720], atol=1e-6
    )
    assert y[2, 0] < 3.58
    assert y[3, 2] < 11.8


def test_observer_tracks_particle_ids_and_conservation():
    water = Liquid("cpu", POSE, CUP, 2.88)
    times = []

    def observe(frame):
        times.append(frame.start_s)
        assert frame.mass_kg * COUNT == TOTAL_ML * 0.001
        assert frame.before.x_cm.shape == (COUNT,)
        assert frame.after.region.shape == (COUNT,)
        np.testing.assert_allclose(frame.kettle_rad_s, 0)
        np.testing.assert_allclose(
            frame.candidates_cm.numpy()[-1]
            + frame.corrections_cm.numpy()[-1],
            frame.after.x_cm.numpy(),
        )

    water.subscribe(observe)
    water.advance(POSE, CUP, 1 / 240)
    np.testing.assert_allclose(times, np.arange(3) / 720)
    v = water.latest
    assert v.cup_ml + v.kettle_ml + v.outside_ml == TOTAL_ML


def test_only_retained_volume_triggers_early_return():
    liquid = SimpleNamespace(latest=Volumes(1.0, 85.0, 30.0, 0.0))
    c = SimpleNamespace(continuum_water=liquid, turn=None, current_angle=50.0)
    tilt(c, 0)
    assert c.turn is None
    liquid.latest = Volumes(2.0, 64.0, 31.0, 20.0)
    tilt(c, 1)
    assert c.turn == liquid.latest
    assert c.current_angle < 50.0


@pytest.mark.parametrize(
    "cup,start,up,ok",
    [
        (21.6, 0.0, 1.0, True),
        (18.71, 0.0, 1.0, False),
        (24.49, 0.0, 1.0, False),
        (21.6, 18.0, 1.0, False),
        (21.6, 0.0, 0.92, False),
    ],
)
def test_success_after_residual_flow(monkeypatch, cup, start, up, ok):
    from sensetwin.envs.sim2real_bench import aud01_pouring as pouring

    monkeypatch.setattr(pouring, "obj_quat_xyzw", lambda *_: None)
    monkeypatch.setattr(pouring, "quat_up_z", lambda _: up)
    liquid = SimpleNamespace(
        initial=Volumes(0.0, 115 - start, 0.0, start),
        latest=Volumes(12.0, 115 - cup, 0.0, cup),
    )
    ctx = SimpleNamespace(
        continuum_water=liquid,
        turn=Volumes(10.0, 93.4, 2.4, 19.2),
        rim_clearance=0.05,
        release_up=up,
        phase_frames={},
        pinch_loads=[],
    )
    success, metrics = pouring.check(ctx)
    assert success is ok
    assert metrics["retained_ml"] == cup
    assert metrics["post_turn_gain_ml"] == cup - 19.2


def test_gravity_over_open_mouth_inverted():
    inverted = POSE.copy()
    inverted[2] = 0.25
    inverted[3:] = [1.0, 0.0, 0.0, 0.0]
    from sensetwin.envs.sim2real_bench.aud01_liquid import transform

    with wp.ScopedDevice("cpu"):
        pose = transform(inverted)
        x = wp.array([[47.0, -11.0, 15.501]], dtype=wp.vec3)
        v = wp.zeros_like(x)
        old = wp.empty_like(x)
        cup = wp.vec3(*(0.01 + CUP * 100))
        wp.launch(
            pbf.predict,
            1,
            inputs=[x, v, old, pose, pose, cup, 1 / 720, None, None],
        )
        regions = wp.empty(1, dtype=int)
        counts = wp.zeros(3, dtype=int)
        wp.launch(pbf.classify, 1, inputs=[x, pose, cup, regions, counts])
        assert regions.numpy()[0] == 1
        assert x.numpy()[0, 2] < 15.5
