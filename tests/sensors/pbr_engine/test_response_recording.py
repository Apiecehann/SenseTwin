"""Replay v4 declarations independently of the production default."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.aud05_drive import interpolate
from sensetwin.envs.sim2real_bench.empirical_a05 import settled
from sensetwin.sensors.audio.pbr_engine.render.response_recording import (
    Shaft, StringRecorder, _binding, restore,
)
from test_string_archive import model
from test_string_session import path


@pytest.fixture(scope="module")
def archive():
    recorder = model(StringRecorder)
    nuts, tips = path()
    block = recorder.render(0, nuts, tips)
    payload, digest = recorder.finish(len(tips))
    session, n, t = restore(payload, digest, len(tips))
    assert block.opening.cavity_j[0] > 0
    np.testing.assert_array_equal(block.pressure_pa,
                                  session.render(0, n, t).pressure_pa)
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        return dict(data)


def replay(data):
    stream = BytesIO()
    np.savez(stream, **data)
    payload = stream.getvalue()
    restore(payload, sha256(payload).hexdigest(), len(data["sample"]))


@pytest.mark.parametrize("version", [1, 2, 3, 5])
def test_version(archive, version):
    with pytest.raises(ValueError, match="unsupported"):
        replay(dict(archive, version=version))


@pytest.mark.parametrize("key", ["tips_m", "distances_m", "body.omega"])
def test_binding(archive, key):
    with pytest.raises(ValueError, match="binding"):
        replay({**archive, key: archive[key] + 1})


@pytest.mark.parametrize(("key", "bad"), [
    ("precision", "fp32"), ("algorithm", "trial"), ("backend", "cuda"),
    ("first_contact", "full"), ("sample_rate", 96_000),
])
def test_metadata(archive, key, bad):
    data = {**archive, key: bad}
    del data["binding"]
    with pytest.raises(ValueError):
        replay(dict(data, binding=_binding(data)))


@pytest.mark.parametrize("policy", ["A", "B"])
@pytest.mark.parametrize("shared", [True, False])
def test_a05(policy, shared):
    seed = Path(__file__).parents[2] / "envs/fixtures/seed42.npz"
    with np.load(seed, allow_pickle=False) as data:
        m = settled(data["preload_n"].item(), sympathetic=shared)
        points = data["tip_m"][:25]
        angles = data["angles_rad"][:25]
    nuts, tips = interpolate(points, angles, m)
    recorder = StringRecorder(
        m.body, m.strings, m.pick, points[0], exterior=m.exterior,
        sources=m.sources, outward_trace=m.outward_trace,
        distances_m=m.distances_m, cavities=m.cavities, graph=m.graph,
        policy=policy,
    )
    expected = recorder.render(0, nuts, tips)
    calibration = m.reference, m.tension_n_rad
    shaft = Shaft(*calibration, angles, 200)
    payload = recorder.finish(len(nuts), shaft=shaft)
    with pytest.raises(ValueError, match="calibration"):
        restore(*payload, len(nuts), calibration=("other", 1))
    session, n, t = restore(*payload, len(nuts), calibration=calibration)
    assert session.graph.pick == m.graph.pick
    assert session._response.policy == int(policy == "B")
    first = session.render(0, n[:200], t[:200])
    last = session.render(200, n[200:], t[200:])
    pressure = np.vstack((first.pressure_pa, last.pressure_pa))
    np.testing.assert_array_equal(expected.pressure_pa, pressure)
    assert last.closing == expected.closing
    angles[-1] += 0.01
    with pytest.raises(ValueError, match="drive mismatch"):
        recorder.finish(len(nuts), shaft=shaft)
