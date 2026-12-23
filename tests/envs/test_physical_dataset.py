"""Offline dataset checks with real drives and a test-only moving port."""

from functools import partial
import json
import subprocess
import sys

import numpy as np
import pytest
import warp as wp

from sensetwin.envs.sim2real_bench import physical_dataset as dataset
from sensetwin.envs.sim2real_bench.audio_publication import verify_fields
from sensetwin.envs.sim2real_bench.physical_archive import replay
from sensetwin.envs.sim2real_bench.physical_capture import capture
from sensetwin.envs.sim2real_bench.physical_scene import SCRAPE, TUNING
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.physics.shared_air import (
    AirGrid, SharedAir, Wall,
)
from sensetwin.sensors.audio.pbr_engine.render.field_microphone import (
    Channel, Microphones,
)


class PortFixture:
    """Impose one measured speed per solver interval on a tube end."""

    def __init__(self, drive):
        self.rate = 30 * drive.scene["steps"].item()
        grid = AirGrid(([0, 6],) * 3, [Wall(0, 0, 1, port=0)])
        self.air = SharedAir(grid)
        self.state = self.air.initial()

    def __call__(self, frame, emit):
        for row in frame.candidates:
            emit(self.state.time_s, partial(self.air.observe, self.state))
            velocity = row.motion[-1].after.twist[:, :3].ravel()
            speed = velocity[np.argmax(abs(velocity))]
            step = self.air.step(self.state, 1 / self.rate, [speed])
            self.state = step.state


SOLVER = "tests.envs.test_physical_dataset:PortFixture"
STATIC = dict(name="fixed", xyz=[1, 0, 0], seed=6)
MOVING = dict(
    name="moving", xyz=[[0, 0, 0], [5, 0, 0]], times=[0, .06],
    facing=[-1, 0, 0], omni=.5, response=[1, -.4], seed=42, noise_pa=.001,
)


def _fresh(tmp_path, path, config):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(config), encoding="utf8")
    output = tmp_path / "data.npz"
    subprocess.run([
        sys.executable, "-B", "-m", dataset.__name__, str(path),
        str(spec), str(output), "--solver", SOLVER,
    ], check=True)
    return _load(output)


def _load(path):
    with np.load(path, allow_pickle=False) as data:
        return verify_fields(data)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="MJWarp requires CUDA")
@pytest.mark.parametrize("task", [SCRAPE, TUNING])
def test_dataset(tmp_path, task):
    path = tmp_path / "episode.zip"
    capture(task, path, frames=2, debug=False)
    config = dict(rate=437, channels=[STATIC, MOVING])
    data = _fresh(tmp_path, path, config)
    with replay(path) as drive:
        _alignment(data, drive)
        _passive(drive, config)
    assert np.any(data["pressure_pa"][:, 0])
    assert data["pressure_pa"].shape == (29, 2)
    channels = json.loads(data["microphones"].item())["channels"]
    assert channels[1] == dict(MOVING, windows=None)
    config["channels"] = [dict(MOVING, windows=[[0, .01], [.04, 1]])]
    output = tmp_path / "cropped.npz"
    dataset.generate(path, config, output, solver=SOLVER)
    cropped = _load(output)
    active = cropped["active"][:, 0]
    assert active[-1] and active[0] and not active[13]
    expected = np.where(active, data["pressure_pa"][:, 1], 0.)
    np.testing.assert_array_equal(cropped["pressure_pa"][:, 0], expected)
    with pytest.raises(ValueError, match="exists"):
        dataset.generate(path, config, path, solver=SOLVER)


def _alignment(data, drive):
    assert data["drive_digest"] == drive.digest
    assert data["origin_s"] == drive.scene["origin"]
    assert json.loads(data["outcome"].item()) == drive.outcome
    for frame in drive:
        i = frame.index
        assert data["time_s"][i] == frame.time_s
        assert data["frame_index"][i] == i
        span = frame.samples(437)
        assert tuple(data["samples"][i]) == (span.start, span.stop)
        np.testing.assert_array_equal(data["action"][i], frame.action)
        np.testing.assert_array_equal(data["state"][i], frame.state)


def _passive(drive, config):
    quiet = PortFixture(drive)
    observed = PortFixture(drive)
    receiver = dataset.Receiver(observed, **config)
    for frame in drive:
        quiet(frame, lambda *_: None)
        receiver(frame, frame.samples(receiver.rate))
        assert quiet.state.energy_j == observed.state.energy_j
        np.testing.assert_array_equal(quiet.state.field, observed.state.field)


def test_directivity_and_path():
    channels = [Channel(**dict(MOVING, omni=a, name=str(a)))
                for a in (0, .5, 1)]
    mics = Microphones(channels, 12000, 48000)

    def wave(xyz):
        np.testing.assert_allclose(xyz[:, 0], 2.5)
        return np.ones(3), mics.facing / AIR_IMPEDANCE

    np.testing.assert_allclose(mics.read(.03, wave), [-1, 0, 1], atol=1e-15)


def test_antialias_and_device():
    n = 48000
    channel = Channel(**dict(STATIC, response=[.5, .5]))
    mics = Microphones([channel], 12000, n)
    t = np.arange(n) / n
    pressure = np.sin(2 * np.pi * 11000 * t) + 2.
    signal, _ = mics.finish(pressure[:, None], 12000)
    np.testing.assert_allclose(signal[100:-100], 2., atol=1e-4)
    with pytest.raises(ValueError, match="higher"):
        Microphones([channel], n + 1, n)


def test_noise_and_response():
    channel = Channel(**dict(STATIC, response=[1., -.5], noise_pa=.1))
    mics = Microphones([channel], 12000, 12000)
    pressure = np.eye(10, 1)
    expected = np.random.default_rng(channel.seed).normal(scale=.1, size=10)
    expected[:2] += [1., -.5]
    signal, _ = mics.finish(pressure, len(pressure))
    np.testing.assert_array_equal(signal[:, 0], expected)


def test_invalid_field_clock():
    def gap(frame, emit):
        emit(1 / 300, None)

    gap.rate = 300
    read = dataset.Receiver(gap, rate=300, channels=[STATIC])
    with pytest.raises(ValueError, match="discontinuity"):
        read(None, slice(0, 10))
