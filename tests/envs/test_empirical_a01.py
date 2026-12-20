"""A01 empirical estimates retain the existing replay and energy gates."""

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.envs.sim2real_bench.aud01_adapter import (
    bind_liquid, replay_liquid,
)
from sensetwin.envs.sim2real_bench.aud01_archive import unpack
from sensetwin.envs.sim2real_bench.aud01_liquid import Liquid
from sensetwin.envs.sim2real_bench.aud01_windows import transfer
from sensetwin.envs.sim2real_bench.empirical_a01 import factory, measure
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
