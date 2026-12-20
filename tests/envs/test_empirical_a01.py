"""A01 empirical estimates retain the existing replay and energy gates."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.envs.sim2real_bench.aud01_adapter import (
    Renderer, bind_liquid, replay_liquid,
)
from sensetwin.envs.sim2real_bench.aud01_archive import unpack
from sensetwin.envs.sim2real_bench.aud01_liquid import Liquid
from sensetwin.envs.sim2real_bench.aud01_windows import transfer
from sensetwin.envs.sim2real_bench.empirical_a01 import factory, measure
from sensetwin.sensors.audio.pbr_engine.render.particle_sources import Wall
from sensetwin.sensors.audio.pbr_engine.render.pour_stream import PRIOR
from tests.envs.test_a01_liquid import CUP, POSE


def liquid():
    water = Liquid("cpu", POSE, CUP, 0.)
    water.x.numpy()[0] = [48., 9., .90]
    water.v.numpy()[0] = [0., 0., -150.]
    with wp.ScopedDevice(water.device):
        water.observe()
    return water


def test_floor_replay():
    water = liquid()
    ctx = SimpleNamespace(continuum_water=water)
    blocks = []
    subscription = bind_liquid(ctx, factory(ctx), blocks.append)
    water.advance(POSE, CUP, 1 / 120)
    payload, digest = subscription.finish(400)
    model, windows = unpack(payload, digest)
    assert "pending-calibration" in model.validation
    track, = windows[0]["tracks"]
    impact, _ = transfer(0, windows[0], track)
    drive, = impact.drives()
    assert 0 < drive.work_j <= impact.loss_j
    audio = replay_liquid(payload, digest, 400)
    np.testing.assert_array_equal(
        audio, np.vstack([b.pressure_pa for b in blocks]),
    )
    delay = 67 + len(model.response) - 1
    assert not audio[:delay].any()
    assert audio[delay:].any()


@pytest.fixture
def frame():
    water = liquid()
    frames = []
    water.subscribe(frames.append)
    water.advance(POSE, CUP, 1 / 720)
    sample, = frames
    assert measure(sample).rows
    return sample


def test_wrong_location(frame):
    frame.candidates_cm.numpy()[:, 0] = [48., -11., .8]
    assert not measure(frame).rows


def test_energy_gain(frame):
    frame.after.v_cm_s.numpy()[0] = [200., 0., 0.]
    assert not measure(frame).rows


def test_no_load(frame):
    frame.corrections_cm.numpy()[:, 0] = 0.
    assert not measure(frame).rows


def _pour():
    ctx = SimpleNamespace(continuum_water=SimpleNamespace(cup=CUP))
    return Renderer(replace(factory(ctx).model, validation=PRIOR)).stream


def _wall(i):
    return Wall(str(i), (0., 0., 1.), (0., 0., 1e-6), (0., 0., -1.), 1e-6)


def test_clocked_work_yields_distributed_onsets_and_smooth_pressure():
    stream = _pour()
    groups = {i * 67: [_wall(i)] for i in range(100)}
    full, events = stream.render(14400, groups)
    assert len({event.sample % 67 for event in events}) > 30
    assert 0 < stream.emitted < stream.work
    assert not stream.tails
    assert np.max(abs(np.diff(full))) < .5 * np.max(abs(full))
    split = _pour()
    chunks = [
        split.render(i, g)[0]
        for i, g in [(1, {0: groups.pop(0)}), (14399, groups)]
    ]
    np.testing.assert_array_equal(full, np.concatenate(chunks))


def test_fill_shortens_column_after_interval():
    stream = _pour()
    _, low = stream.render(67, {0: [_wall(0)]})
    stream.column_m -= .007
    _, high = stream.render(67, {67: [_wall(1)]})
    assert high[0].hz > low[0].hz


def test_net_flow_shapes_wake_without_adding_work():
    ctx = SimpleNamespace(continuum_water=SimpleNamespace(cup=CUP))
    renderer = Renderer(replace(factory(ctx).model, validation=PRIOR))
    window = dict(start=0., dt=.075, tracks=[], net_cup_m3_s=8e-6)
    assert not renderer.render(window).pressure_pa.any()
    stream = renderer.stream
    assert 0 < stream.flow_ml_s < 8.
    still = _pour()
    still.column_m = stream.column_m
    slow, _ = still.render(7200, {0: [_wall(0)]})
    fast, _ = stream.render(7200, {stream.cursor: [_wall(0)]})
    assert stream.emitted == pytest.approx(still.emitted, abs=1e-20)
    assert np.linalg.norm(fast[2000:]) > np.linalg.norm(slow[2000:])
    assert not fast[6200:].any()


def _flow():
    ctx = SimpleNamespace(continuum_water=SimpleNamespace(cup=CUP))
    return Renderer(factory(ctx).model).stream


def test_flow_energy_and_chunk_invariance():
    stream = _flow()
    full, events = stream.render(9000, {40: [_wall(1)]})
    assert not events
    assert not full[:40].any()
    assert full[6400:].any()
    total = stream.emitted + stream.store + stream.mixing
    assert total == pytest.approx(stream.budget, abs=1e-23)
    assert 0 < stream.emitted < stream.budget < stream.work
    split = _flow()
    a, _ = split.render(67, {40: [_wall(1)]})
    b, _ = split.render(8933, {})
    np.testing.assert_array_equal(full, np.concatenate((a, b)))


def test_flow_controls_spectrum_without_supplying_work():
    stream = _flow()
    stream.flow_ml_s = 7.
    assert not stream.render(67, {})[0].any()
    still = _flow()
    still.render(67, {})
    slow, _ = still.render(800, {67: [_wall(2)]})
    fast, _ = stream.render(800, {67: [_wall(2)]})
    assert stream.budget == still.budget
    assert not np.array_equal(slow, fast)
