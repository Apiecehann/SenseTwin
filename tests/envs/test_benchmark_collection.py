"""Bench collection driver persistence and command-line checks."""

import json
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import collector
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec


@pytest.mark.parametrize(("field", "value"), [("width", -1), ("height", 0)])
def test_invalid_resolution_preserves_existing_archive(tmp_path, field, value):
    task = SimpleNamespace(task_id="task", modality="audio")
    path = tmp_path / "task_episodes.h5"
    with h5py.File(path, "w") as archive:
        archive["episode_0000"] = [42]
    with pytest.raises(ValueError, match=f"dataset_{field}"):
        collector.collect_benchmark_dataset(
            task, out_dir=tmp_path, **{f"camera_{field}": value},
        )
    with h5py.File(path) as archive:
        assert archive["episode_0000"][0] == 42


@pytest.mark.parametrize(
    ("field", "value"), [("num_episodes", 0), ("max_attempts_per_ep", 0)],
)
def test_nonpositive_counts_preserve_existing_archive(tmp_path, field, value):
    task = SimpleNamespace(task_id="task", modality="audio")
    path = tmp_path / "task_episodes.h5"
    with h5py.File(path, "w") as archive:
        archive["episode_0000"] = [42]
    with pytest.raises(ValueError, match=field):
        collector.collect_benchmark_dataset(
            task, out_dir=tmp_path, **{field: value},
        )
    with h5py.File(path) as archive:
        assert archive["episode_0000"][0] == 42


def test_successive_variants_keep_their_own_drivers_and_wrist_frames(
    tmp_path, monkeypatch,
):
    from sensetwin.envs.sim2real_bench import collector_record
    from sensetwin.envs.sim2real_bench import collector_runtime
    from sensetwin.envs.sim2real_bench.collector_hdf5 import EpisodeCapture

    task = SimpleNamespace(task_id="test", modality="audio",
                           robot_mode="aloha_bimanual",
                           duration_s=1, audio_meta={}, num_variants=2)
    spec = EpisodeSpec(seed=7)
    env = SimpleNamespace(context=lambda index: SimpleNamespace(ep_spec=spec),
                          close=lambda: None)
    monkeypatch.setattr(collector, "_build_env", lambda *a, **kw: env)
    monkeypatch.setattr(
        collector_record, "synthesize_fast_audio_mel",
        lambda *args, friction, impacts: np.zeros((1, 8)),
    )

    def attempt(env, task, *, seed, **kwargs):
        capture = EpisodeCapture(states=[np.zeros(14)], actions=[np.zeros(14)],
                                 pointcloud=[np.zeros((1, 3))],
                                 jaw_force=[np.zeros(6)])
        image = np.zeros((1, 12, 20, 3), dtype=np.uint8)
        capture.add_cameras({
            "camera:scene": {"values": image},
            "camera:wrist_left": {"values": image},
            "camera:wrist_right": {"values": image + 255},
        }, 0)
        return dict(success=True, elapsed_s=0, metrics={},
                    capture=capture, seed=seed, spec=spec,
                    times=np.zeros(1), forces=np.array([seed]),
                    speeds=np.zeros(1),
                    activities=np.zeros(1), events=[],
                    impacts=[], friction=[])

    monkeypatch.setattr(collector_runtime, "_run_attempt", attempt)
    summary = collector.collect_benchmark_dataset(
        task, out_dir=tmp_path, num_episodes=2, base_seed=7,
        camera_width=20, camera_height=12, tactile_type="none",
    )
    assert [ep["saved_idx"] for ep in summary["episodes"]] == [0, 1]
    with h5py.File(summary["h5_path"]) as archive:
        for i, seed in enumerate((7, 10007)):
            group = archive[f"episode_{i:04d}"]
            assert json.loads(group.attrs["meta"])["index"] == i
            wrist = group["observation.images.wrist"][:]
            assert wrist.shape == (1, 12, 20, 3)
            assert (wrist[:, :, 0] == 255).all()
            assert (wrist[:, :, -1] == 0).all()
            folder = tmp_path / "contact_drivers"
            with np.load(folder / f"ep_{i:04d}_driver.npz") as driver:
                assert json.loads(driver["friction_json"].item()) == []
                assert driver["force_n"].tolist() == [seed]
    headless_summary = collector.collect_benchmark_dataset(
        task, out_dir=tmp_path / "headless", num_episodes=2, base_seed=7,
        headless=True, camera_width=20, camera_height=12, tactile_type="none",
    )
    assert headless_summary["passed_episodes"] == 2
    assert headless_summary["saved_episodes"] == 0
    saved = [ep["saved_idx"] for ep in headless_summary["episodes"]]
    assert saved == [None, None]


@pytest.mark.parametrize("entry", ["bench", "run_one"])
@pytest.mark.parametrize("mode", ["collect", "run"])
def test_cli_passes_explicit_zero_dimensions(monkeypatch, entry, mode):
    from scripts import bench
    from sensetwin.envs.sim2real_bench import harness, run_one

    def check(task, **options):
        prefix = "camera_" if mode == "collect" else ""
        assert options[prefix + "width"] == options[prefix + "height"] == 0
        raise ValueError("invalid grid")

    argv = ["task", "--width", "0", "--height", "0"]
    tasks = {"task": SimpleNamespace()}
    if entry == "bench":
        monkeypatch.setattr(bench, "_load_manip_tasks", lambda: tasks)
        monkeypatch.setattr(collector, "collect_benchmark_dataset", check)
        monkeypatch.setattr(harness, "run_benchmark_task", check)
        with pytest.raises(ValueError, match="invalid grid"):
            bench.main([mode, *argv])
    else:
        monkeypatch.setattr(run_one, "all_tasks", lambda: tasks)
        monkeypatch.setattr(run_one, "collect_benchmark_dataset", check)
        monkeypatch.setattr(run_one, "run_benchmark_task", check)
        if mode == "collect":
            argv.append("--collect")
        monkeypatch.setattr(sys, "argv", ["run_one", *argv])
        with pytest.raises(ValueError, match="invalid grid"):
            run_one.main()


@pytest.mark.parametrize(("passed", "exit_code"), [(2, 0), (1, 1)])
def test_run_one_headless_reports_pass_count(monkeypatch, passed, exit_code):
    from sensetwin.envs.sim2real_bench import run_one

    argv = ["run_one", "task", "--episodes", "2", "--headless"]
    monkeypatch.setattr(sys, "argv", argv)
    tasks = {"task": SimpleNamespace()}
    monkeypatch.setattr(run_one, "all_tasks", lambda: tasks)
    summary = dict(passed_episodes=passed, saved_episodes=0)
    monkeypatch.setattr(
        run_one, "collect_benchmark_dataset", lambda *a, **kw: summary,
    )
    with pytest.raises(SystemExit) as result:
        run_one.main()
    assert result.value.code == exit_code
