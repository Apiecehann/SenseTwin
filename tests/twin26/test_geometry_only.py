"""D-series pilots use the cameras, without fabricated pressure or microphone channels."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.multimodal.newton_trace import NewtonTrace
from sensetwin.learning.twin26.adapter import UnifiedTwin26PolicyAdapter
from sensetwin.learning.twin26.dataset_protocol import Twin26WindowDataset
from sensetwin.learning.twin26.evaluator import SyntheticBenchEnv, Twin26ClosedLoopEvaluator
from sensetwin.learning.twin26.scheduler import Twin26DAGScheduler
from sensetwin.paths import CONFIGS_DIR


def test_geometric_layout():
    from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout

    for i in range(1, 9):
        task = resolve_task(f"D{i:02d}")
        dim = 8 if i <= 5 else 14
        assert pilot_layout(task) == ("joint", dim, dim, ())
        assert pilot_layout(task, historical_pads=True)[3] == tuple(range(2 if i <= 5 else 4))


def test_rgb_hook_never_reads_contacts(tmp_path):
    trace = NewtonTrace(object())
    camera = dict(timing=np.zeros((1, 4)), pose=np.zeros((1, 7)))
    trace.before(0, ["scene", "wrist"], {"camera:scene": camera, "camera:wrist": camera})
    trace.save(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["camera_stream.npz"]
    with np.load(tmp_path / "camera_stream.npz") as data:
        assert set(data) == {"hz", "rgb_pose", "rgb_timing", "render"}


@pytest.mark.parametrize("suite", ["track_3d", "main_table1_16gpus"])
def test_d_series_schedule(tmp_path, suite):
    jobs = Twin26DAGScheduler(CONFIGS_DIR / "twin26" / (suite + ".json"), run_root=tmp_path).jobs
    geometric = [job for job in jobs if job.task_id.startswith("3d_")]
    assert len({job.task_id for job in geometric if job.stage == "train"}) == 8
    assert all("event" not in j.policy_id and j.stage != "intervene" for j in geometric)
    assert any(j.policy_id == "fastwam" for j in geometric)
    if suite == "main_table1_16gpus":
        assert any("event" in j.policy_id and j.task_id.startswith("omni_") for j in jobs)


def assert_visual(sample):
    assert {"images", "state", "pointcloud"} <= sample.keys()
    assert not any(
        k.startswith(("tactile", "audio", "pibe_", "event_", "aux_gate", "aux_jaw", "aux_next"))
        for k in sample
    )


@pytest.mark.parametrize("mode", ["full_episode", "paired_contact_start"])
def test_geometry_evaluation_without_event_bank(mode):
    class Dummy(torch.nn.Module):
        def predict_chunk(self, batch, **kwargs):
            assert_visual(batch)
            return torch.zeros((1, 8, 8))

    tid = resolve_task("D01").task_id
    robot = "franka_robotiq"
    adapter = UnifiedTwin26PolicyAdapter("act", Dummy(), robot_mode=robot)
    evaluator = Twin26ClosedLoopEvaluator(
        lambda: SyntheticBenchEnv(task_id=tid, handoff_step=2),
        task_id=tid, robot_mode=robot, max_steps=6, handoff_step=2,
    )
    episode = evaluator.run_single_episode(adapter, seed=0, mode=mode)
    assert episode["replans"] and not episode["recorded_mel_frames"] and not episode["recorded_tac_frames"]
    with pytest.raises(ValueError, match="interventions"):
        evaluator.run_single_episode(adapter, seed=0, mode=mode, intervention="mute_audio")


@pytest.mark.skipif(not os.getenv("SENSETWIN_GEOMETRY_INSPECT"), reason="requires tx8 camera-only D01-D08")
@pytest.mark.parametrize("code", [f"D{i:02d}" for i in range(1, 9)])
def test_geometry_record(code):
    base = Path(os.environ["SENSETWIN_GEOMETRY_INSPECT"])
    doc = json.loads((base / "progress" / (code + ".json")).read_text())
    assert doc["stage"] == "pilot_readback" and doc["expert"]["passed"]
    assert len(doc["episodes"]) == (2 if code in {"D01", "D03", "D04"} else 1)
    for name, report in doc["episodes"].items():
        assert report["modality_requirement"] == "geometry_only" and not report["training_admitted"]
        path = base / "shards" / f"{code}-{name}.h5"
        with h5py.File(path) as h:
            ep = h["episode_0000"]
            assert set(ep["native"]) == {"state", "command"}
            expected = {"depth:" + camera for camera in report["cameras"]}
            assert set(ep["observation.sensors"]) == expected | {"pointcloud_fused:workspace"}
        ds = Twin26WindowDataset(path, inspect_pilot=True, require_track_modalities=True)
        assert ds.geometry_only and ds.manifest.num_tactile_pads == 0
        assert len(ds) == report["frames"]
        for i in (0, len(ds) - 1):
            item = ds[i]
            assert_visual(item)
            assert item["pointcloud"].shape == (2048, 6)
            assert list(item["actions"].shape) == report["shape"]["actions"]
