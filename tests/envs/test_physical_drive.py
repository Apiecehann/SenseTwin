"""Drive-only Bench capture and offline verification in a new process."""

from io import BytesIO
import json
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import warp as wp

from sensetwin.envs.sim2real_bench import physical_archive as archive
from sensetwin.envs.sim2real_bench import physical_capture as capture
from sensetwin.envs.sim2real_bench import physical_replay as replay
from sensetwin.envs.sim2real_bench import strict_audio
from sensetwin.envs.sim2real_bench.physical_frame import unpack
from sensetwin.envs.sim2real_bench.physical_scene import SCRAPE, TUNING
from tests.envs.test_audio_intervals import first_interval

pytestmark = pytest.mark.skipif(
    not wp.is_cuda_available(), reason="MJWarp requires CUDA",
)


def _forbidden(*args, **kwargs):
    pytest.fail("unexpected online audio")


@pytest.fixture(scope="module", params=[SCRAPE, TUNING])
def episode(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("drive") / "episode.zip"
    plan = capture.Intervals(first_interval, 1)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(capture, "Intervals", lambda: plan)
        patch.setattr(strict_audio, "start", _forbidden)
        env = capture.benchmark_env_class()
        patch.setattr(env, "enable_contact_audio", _forbidden)
        capture.capture(request.param, path, frames=2)
    return path


def test_fresh_process(episode):
    result = subprocess.check_output([
        sys.executable, "-B", "-m", replay.__name__, str(episode),
    ], text=True)
    summary = json.loads(result.splitlines()[-1])
    assert summary == replay.inspect(episode)
    assert summary["intervals"] == 66
    assert summary["contacts"] > 0
    assert summary["outcome"] is None


def _render(frame, span):
    return np.arange(span.start, span.stop)


def test_repeated_stream(episode):
    with archive.replay(episode) as drive:
        assert (drive.track is not None) == (drive.scene["task"] == TUNING)
        assert set(drive._stream.namelist()) <= {
            "scene", "track", "manifest", "0", "1",
        }
        first, last = replay.observe(drive, _render, 22051)
        assert first.samples == slice(0, 735)
        assert last.samples == slice(735, 1470)
        frame = next(iter(drive))
        assert frame.samples(48000) == slice(0, 1600)
        assert frame.candidates[0].start == drive.scene["origin"]
        first_step = frame.candidates[0]
        assert first_step.attempt == 1
        assert len(first_step.motion) == 2
        assert first_step.motion[1].start == first_step.motion[0].dt
        assert frame.action.size and frame.state.size
        _compare(first.frame, frame)
        with pytest.raises(ValueError, match="sample count"):
            next(replay.observe(drive, lambda *_: np.zeros(2), 48000))


def _compare(a, b):
    for x, y in zip(a.candidates, b.candidates, strict=True):
        u = x.motion[0]
        v = y.motion[0]
        np.testing.assert_array_equal(u.after.pose, v.after.pose)
        np.testing.assert_array_equal(u.impulses.linear, v.impulses.linear)
        assert not u.after.twist.flags.writeable


def test_missing_frame(episode):
    data = BytesIO()
    with ZipFile(episode) as source, ZipFile(data, "w") as incomplete:
        for name in set(source.namelist()) - {"1"}:
            incomplete.writestr(name, source.read(name))
    with pytest.raises(ValueError, match="missing frames"):
        with archive.replay(data):
            pytest.fail("incomplete archive accepted")


def test_invalid_partition(episode):
    with archive.replay(episode) as drive:
        data = archive._read(drive._stream, "0", drive._frames[0])
        data["duration"][1] /= 2
        with pytest.raises(ValueError, match="short solver"):
            unpack(drive.scene, data, 0)
        data["time"] = np.array(.1)
        with pytest.raises(ValueError, match="action clock"):
            unpack(drive.scene, data, 0)
