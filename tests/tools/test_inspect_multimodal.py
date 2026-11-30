"""An episode can start after simulation warm-up without acquiring future frames."""
import json

import h5py
import numpy as np
import pytest

from tools import inspect_multimodal as entry


@pytest.fixture
def episode(tmp_path):
    path = tmp_path / "sample.h5"
    times = np.array([2., 2.1, 2.2])
    timing = np.column_stack([np.full(3, 14.), np.full(3, 14.), times + 12., np.ones(3)])
    pose = np.tile([0., 0., 0., 0., 0., 0., 1.], (3, 1))
    manifest = {
        "fps": 10.,
        "state": {"blocks": [{"name": "force.contact", "offset": 0, "width": 6},
                             {"name": "force.valid", "offset": 6, "width": 1}]},
        "source": {"spec": {"observations": {"groups": [
            {"name": "force", "metadata": {"body_order": ["left", "right"]}}]}}},
    }
    with h5py.File(path, "w") as handle:
        handle.attrs["manifest"] = json.dumps(manifest)
        group = handle.create_group("episode_0000")
        group.attrs["meta"] = json.dumps({"seed": 7, "success": False})
        group["timestamp"] = times
        group["observation.state"] = np.ones((3, 7), dtype=np.float32)
        sensors = group.create_group("observation.sensors")
        for name, channels in (("camera", 3), ("depth", 2), ("pointcloud", 4)):
            sample = sensors.create_group(f"{name}:scene")
            sample["values"] = np.ones((3, 2, 2, channels),
                                      dtype=np.uint8 if name == "camera" else np.float32)
            sample["pose"] = pose
            sample["timing"] = timing
    return path


def test_inspection_shifts_both_video_clocks_and_preserves_raw_csv_time(episode, tmp_path, monkeypatch):
    labels = []
    original = entry.ImageDraw.ImageDraw.text

    def capture(self, xy, text, *args, **kwargs):
        labels.append(text)
        return original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(entry.ImageDraw.ImageDraw, "text", capture)
    output = tmp_path / "inspection"
    result = entry.inspect(episode, output, row=1)
    assert result["episode_origin_simulation_s"] == 12.
    assert result["max_camera_age_s"] == pytest.approx(.2)
    assert any("t=2.000 acquired=2.000 (episode s)" in text for text in labels)
    assert any("t=2.200 acquired=2.000 (episode s)" in text for text in labels)
    rows = np.genfromtxt(output / "force.csv", delimiter=",", names=True)
    np.testing.assert_allclose(rows["episode_time_s"], [2., 2.1, 2.2])
    np.testing.assert_allclose(rows["simulation_decision_time_s"], [14., 14.1, 14.2])
    assert (output / "observations.mp4").stat().st_size > 0


def test_inspection_rejects_a_sensor_on_a_different_decision_clock(episode, tmp_path):
    with h5py.File(episode, "r+") as handle:
        handle["episode_0000/observation.sensors/depth:scene/timing"][1, 2] += .5
    with pytest.raises(ValueError, match="depth decision times disagree"):
        entry.inspect(episode, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()
