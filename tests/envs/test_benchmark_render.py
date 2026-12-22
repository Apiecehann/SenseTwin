"""The benchmark render statement, mount layout and HDF5 render metadata."""

from __future__ import annotations

import json
import sys

import h5py
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bench import build_parser as build_bench_parser
from sensetwin.envs.sim2real_bench import all_tasks
from sensetwin.envs.sim2real_bench import collector
from sensetwin.envs.sim2real_bench.benchmark_config import benchmark_cfg
from sensetwin.envs.sim2real_bench.benchmark_render import (
    BenchmarkRenderCfg,
    render_metadata,
)
from sensetwin.envs.sim2real_bench.collector_schema import (
    episode_meta,
    manifest,
)
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec


def test_render_cfg_defaults_and_observer_grid() -> None:
    cfg = BenchmarkRenderCfg()
    assert (cfg.dataset_width, cfg.dataset_height) == (320, 240)
    assert (cfg.presentation_width, cfg.presentation_height) == (640, 480)
    assert cfg.steps_per_frame() == 1
    assert cfg.observer_resolution() == (640, 480)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("presentation_width", 641),
        ("presentation_height", 0),
        ("dataset_width", -1),
        ("spp", 0),
        ("samples_per_iteration", 0),
        ("render_mode", "Raster"),
    ],
)
def test_render_cfg_refuses_invalid_statement(
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError):
        BenchmarkRenderCfg(**{field: value})


def test_render_cfg_steps_cover_the_sample_count() -> None:
    cfg = BenchmarkRenderCfg(spp=9, samples_per_iteration=4)
    assert cfg.steps_per_frame() == 3


def test_benchmark_cfg_keeps_dataset_and_presentation_grids() -> None:
    task = all_tasks()["tac_06_credit_card_pos"]
    cfg = benchmark_cfg(
        task,
        width=640,
        height=480,
        presentation_width=800,
        presentation_height=600,
    )
    mounts = {mount.name: mount for mount in cfg.sensors.resolved_mounts()}
    assert (mounts["scene"].width, mounts["scene"].height) == (640, 480)
    assert (mounts["wrist"].width, mounts["wrist"].height) == (640, 480)
    assert cfg.benchmark_render.dataset_width == 640
    assert cfg.benchmark_render.presentation_width == 800
    assert cfg.benchmark_render.presentation_height == 600


def test_render_metadata_records_both_channels() -> None:
    task = all_tasks()["tac_06_credit_card_pos"]
    cfg = benchmark_cfg(task, width=320, height=240)
    block = render_metadata(cfg, tactile_type="xense")
    assert block["dataset"]["width"] == 320
    assert block["dataset"]["cameras"]["scene"] == {
        "width": 320,
        "height": 240,
        "renderer": "ovrtx",
    }
    assert block["presentation"]["width"] == 640
    assert block["presentation"]["render_mode"] == "PathTracing"
    assert block["presentation"]["spp"] == 4
    assert block["tactile"]["type"] == "xense"
    assert block["tactile"]["resolution"] == [128, 128]


def test_hdf5_metadata_adds_render_without_changing_existing_keys() -> None:
    task = all_tasks()["tac_06_credit_card_pos"]
    render = {"dataset": {"width": 320, "height": 240}}
    document = manifest(task, "xense", 22, 8, 1, render=render)
    assert document["render"] == render
    assert document["robot"]["name"] == "franka_robotiq_xense"
    assert document["source"]["task_id"] == task.task_id
    meta = episode_meta(
        0,
        task,
        "xense",
        10,
        30,
        {},
        EpisodeSpec(seed=1),
        0,
        render=render,
    )
    assert meta["render"] == render
    assert meta["task"] == task.task_id
    json.dumps(document)
    json.dumps(meta)


def test_collector_builds_env_at_the_stated_dataset_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    class FakeEnv:
        def __init__(self, cfg: object) -> None:
            self.cfg = cfg
            captured["cfg"] = cfg

    monkeypatch.setattr(collector, "BenchmarkEnv", FakeEnv)
    task = all_tasks()["tac_06_credit_card_pos"]
    collector._build_env(
        task,
        0,
        headless=False,
        tactile_type="xense",
        tactile_res=128,
        record_tactile=False,
        camera_width=640,
        camera_height=480,
    )
    cfg = captured["cfg"]
    mounts = {mount.name: mount for mount in cfg.sensors.resolved_mounts()}
    assert (mounts["scene"].width, mounts["scene"].height) == (640, 480)
    assert cfg.benchmark_render.dataset_width == 640


def test_bench_cli_states_the_render_grids() -> None:
    parser = build_bench_parser()
    run = parser.parse_args(["run", "tac_06_credit_card_pos"])
    assert run.width is None
    assert run.height is None
    assert run.spp == 4
    assert run.render_mode == "PathTracing"
    assert run.denoise is True
    collect = parser.parse_args(
        ["collect", "tac_06_credit_card_pos", "--width", "640"]
    )
    assert collect.width == 640
    assert collect.height is None


@pytest.mark.parametrize(("field", "value"), [("width", -1), ("height", 0)])
def test_invalid_resolution_preserves_existing_archive(tmp_path, field, value):
    task = SimpleNamespace(task_id="task", modality="audio")
    path = tmp_path / "task_episodes.h5"
    with h5py.File(path, "w") as archive:
        archive["episode_0000"] = [42]
    with pytest.raises(ValueError, match=f"dataset_{field}"):
        collector.collect_benchmark_dataset(task, out_dir=tmp_path, **{f"camera_{field}": value})
    with h5py.File(path) as archive:
        assert archive["episode_0000"][0] == 42


@pytest.mark.parametrize(("field", "value"), [("num_episodes", 0), ("max_attempts_per_ep", 0)])
def test_nonpositive_counts_preserve_existing_archive(tmp_path, field, value):
    task = SimpleNamespace(task_id="task", modality="audio")
    path = tmp_path / "task_episodes.h5"
    with h5py.File(path, "w") as archive:
        archive["episode_0000"] = [42]
    with pytest.raises(ValueError, match=field):
        collector.collect_benchmark_dataset(task, out_dir=tmp_path, **{field: value})
    with h5py.File(path) as archive:
        assert archive["episode_0000"][0] == 42


def test_successive_variants_keep_their_own_drivers_and_wrist_frames(tmp_path, monkeypatch):
    from sensetwin.envs.sim2real_bench import collector_record, collector_runtime
    from sensetwin.envs.sim2real_bench.collector_hdf5 import EpisodeCapture

    task = SimpleNamespace(task_id="test", modality="audio", robot_mode="aloha_bimanual",
                           duration_s=1, audio_meta={}, num_variants=2)
    spec = EpisodeSpec(seed=7)
    env = SimpleNamespace(context=lambda index: SimpleNamespace(ep_spec=spec), close=lambda: None)
    monkeypatch.setattr(collector, "_build_env", lambda *a, **kw: env)
    monkeypatch.setattr(collector_record, "synthesize_fast_audio_mel", lambda *args: np.zeros((1, 8)))

    def attempt(env, task, *, seed, **kwargs):
        capture = EpisodeCapture(states=[np.zeros(14)], actions=[np.zeros(14)],
                                 pointcloud=[np.zeros((1, 3))], jaw_force=[np.zeros(6)])
        image = np.zeros((1, 12, 20, 3), dtype=np.uint8)
        capture.add_cameras({
            "camera:scene": {"values": image},
            "camera:wrist_left": {"values": image},
            "camera:wrist_right": {"values": image + 255},
        }, 0)
        return dict(success=True, elapsed_s=0, metrics={}, capture=capture, seed=seed, spec=spec,
                    times=np.zeros(1), forces=np.array([seed]), speeds=np.zeros(1),
                    activities=np.zeros(1), events=[])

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
            assert (wrist[:, :, 0] == 255).all() and (wrist[:, :, -1] == 0).all()
            with np.load(tmp_path / "contact_drivers" / f"ep_{i:04d}_driver.npz") as driver:
                assert driver["force_n"].tolist() == [seed]
    headless_summary = collector.collect_benchmark_dataset(
        task, out_dir=tmp_path / "headless", num_episodes=2, base_seed=7,
        headless=True, camera_width=20, camera_height=12, tactile_type="none",
    )
    assert headless_summary["passed_episodes"] == 2
    assert headless_summary["saved_episodes"] == 0
    assert [ep["saved_idx"] for ep in headless_summary["episodes"]] == [None, None]


@pytest.mark.parametrize("entry", ["bench", "run_one"])
@pytest.mark.parametrize("mode", ["collect", "run"])
def test_cli_passes_explicit_zero_dimensions(monkeypatch, entry, mode):
    from scripts import bench
    from sensetwin.envs.sim2real_bench import harness, run_one

    def check(task, **options):
        prefix = "camera_" if mode == "collect" else ""
        assert (options[prefix + "width"], options[prefix + "height"]) == (0, 0)
        raise ValueError("invalid grid")

    argv = ["task", "--width", "0", "--height", "0"]
    tasks = {"task": object()}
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

    monkeypatch.setattr(sys, "argv", ["run_one", "task", "--episodes", "2", "--headless"])
    monkeypatch.setattr(run_one, "all_tasks", lambda: {"task": object()})
    monkeypatch.setattr(run_one, "collect_benchmark_dataset",
                        lambda *a, **kw: dict(passed_episodes=passed, saved_episodes=0))
    with pytest.raises(SystemExit) as result:
        run_one.main()
    assert result.value.code == exit_code
