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
from sensetwin.envs.sim2real_bench.harness_montage import (
    compose_montage,
    montage_layout,
)
from sensetwin.envs.sim2real_bench.observer_product import (
    _build_layer,
    observer_product_paths,
)
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec


@pytest.mark.parametrize("split", [True, False])
def test_rose_preload_preserves_pd_for_each_jaw(split):
    from sensetwin.envs.sim2real_bench.d05_flower_vase import _jaw_parameters

    rows = [[0, -10.5, 0], [0, 0, -2.4]] if split else [[0, -10.5, -2.4]]
    ids = [0] + [1]*len(rows) + [2]*len(rows)
    model = SimpleNamespace(
        nu=len(ids), actuator_trnid=np.array([[i,-1] for i in ids]),
        actuator_trntype=np.zeros(len(ids)), actuator_biasprm=np.array([[0, -5, 0]] + rows*2),
        joint=lambda i: SimpleNamespace(name=["arm", "left_driver_joint", "right_driver_joint"][i]))
    result = _jaw_parameters(model)
    assert 0 not in result
    for j in (1, 2):
        gains = [v for i,v in result.items() if ids[i] == j]
        np.testing.assert_allclose(np.sum(gains,axis=0)[1:], [-32., -1.4])
        assert gains[0][0] == 32.
        if split:
            assert gains[1][0] == 1.4


def test_ready_pose_preserves_scipy_rotation():
    import torch
    from scipy.spatial.transform import Rotation
    from sensetwin.envs.sim2real_bench.task_kit import _eval_rot

    ctx = SimpleNamespace(device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    pose = Rotation.from_euler("zx", [-58, 180], degrees=True).as_matrix()
    for source in (pose, lambda _: pose):
        rot = _eval_rot(source, ctx)
        assert rot.shape == (3, 3) and rot.device == ctx.device and rot.dtype == torch.float32
        np.testing.assert_allclose(rot.cpu().numpy(), pose, atol=1e-7)


def test_board_monitor_keeps_newton_device_and_per_environment_peaks(monkeypatch):
    import torch
    from sensetwin.envs.sim2real_bench import tac_03_tilt_whiteboard_wipe as board

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    keys = ("wipe", "zone_0", "zone_1", "zone_2", "zone_3")
    values = torch.arange(10, device=device, dtype=torch.float32).reshape(5, 2)
    ctx = SimpleNamespace(pair_monitors={
        name: SimpleNamespace(read=lambda i=i: values[i]) for i, name in enumerate(keys)
    })
    monkeypatch.setattr(board, "obj_pos", lambda *_: np.zeros(3))
    monkeypatch.setattr(board, "obj_quat_xyzw", lambda *_: np.array([0.,0.,0.,1.]))
    board._monitor(ctx)
    for tick in range(2):
        for i, key in enumerate(keys):
            window = ctx.pair_monitors[key]
            actual = window.read()
            assert actual.device == device
            torch.testing.assert_close(actual, values[i])
            assert window.samples[-1] == 10 * tick + 2 * i + 1
        values.add_(10)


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


def test_dataset_lighting_and_sampling(monkeypatch):
    from pxr import Usd, UsdLux
    from sensetwin.envs.sim2real_bench.benchmark_scene import _adjust_lights

    monkeypatch.setenv("SENSETWIN_OVRTX_CAMERA_SPP", "8")
    monkeypatch.setenv("SENSETWIN_STUDIO_EXPOSURE_EV", "2.5")
    monkeypatch.delenv("SENSETWIN_OVRTX_RTXAA", raising=False)
    stage = Usd.Stage.CreateInMemory()
    key = UsdLux.RectLight.Define(stage, "/Key")
    key.CreateExposureAttr(1.0)
    fill = UsdLux.DomeLight.Define(stage, "/Dome")
    cfg = benchmark_cfg(all_tasks()["tac_06_credit_card_pos"], width=320, height=240)
    meta = render_metadata(cfg)["dataset"]
    assert meta["spp"] == meta["samples_per_iteration"] == 8
    assert meta["render_mode"] == "PathTracing" and meta["denoise"]
    _adjust_lights(stage, meta["studio_exposure_ev"])
    assert key.GetExposureAttr().Get() == 3.5
    assert fill.GetExposureAttr().Get() == 2.5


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


def test_montage_layout_for_franka_and_aloha() -> None:
    franka = montage_layout(("scene", "wrist"), ("left", "right"), 640, 480)
    assert (franka.width, franka.height) == (1280, 960)
    assert (franka.columns, franka.rows) == (2, 2)
    aloha = montage_layout(
        ("scene", "wrist_left", "wrist_right"),
        ("screen_left_l", "screen_left_r", "screen_right_l", "screen_right_r"),
        640,
        480,
    )
    assert (aloha.width, aloha.height) == (2560, 960)
    assert (aloha.columns, aloha.rows) == (4, 2)
    no_tactile = montage_layout(("scene", "wrist"), (), 640, 480)
    assert (no_tactile.width, no_tactile.height) == (1280, 480)
    assert no_tactile.rows == 1


def test_montage_camera_frames_are_not_resized() -> None:
    layout = montage_layout(("scene",), (), 640, 480)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="montage tile"):
        compose_montage({"scene": frame}, None, layout)


def test_montage_keeps_tactile_aspect() -> None:
    layout = montage_layout(("scene",), ("left",), 640, 480)
    camera = np.full((480, 640, 3), 200, dtype=np.uint8)
    tactile = np.full((128, 128, 3), 255, dtype=np.uint8)
    frame = compose_montage(
        {"scene": camera},
        {"left": tactile},
        layout,
    )
    assert frame.shape == (960, 640, 3)
    # The pad is fitted to a 480-pixel square, so its bright centre is
    # surrounded by the montage background rather than stretched over 640 px.
    middle = frame[480 + 240, 320]
    assert int(middle.mean()) > 200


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


def test_observer_product_paths_and_layer() -> None:
    cfg = BenchmarkRenderCfg(
        presentation_width=640,
        presentation_height=480,
        spp=4,
        samples_per_iteration=4,
    )
    paths = observer_product_paths(("scene", "wrist"))
    assert paths == {
        "scene": "/SenseTwinObserver/scene",
        "wrist": "/SenseTwinObserver/wrist",
    }
    cameras = {
        "scene": "/World/envs/env_0/Camera_scene",
        "wrist": "/World/envs/env_0/Robot/Camera_wrist",
    }
    usd = _build_layer(paths, cameras, cfg)
    assert 'def RenderProduct "scene"' in usd
    assert 'def RenderProduct "wrist"' in usd
    assert 'omni:rtx:rendermode' in usd
    assert '"PathTracing"' in usd
    assert 'omni:rtx:pt:samplesPerPixel' in usd
    assert 'maxBounces' not in usd
    assert cameras["scene"] in usd
    assert 'defaultPrim = "SenseTwinObserver"' in usd


def test_observer_reader_refuses_a_non_ovrtx_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sensetwin.envs.sim2real_bench import harness_observer

    task = all_tasks()["tac_06_credit_card_pos"]
    cfg = benchmark_cfg(task)
    env = SimpleNamespace(cfg=cfg, scene={}, visual_tactile=None)
    monkeypatch.setattr(
        harness_observer,
        "stage_renderer",
        lambda *_args, **_kwargs: None,
    )
    with pytest.raises(RuntimeError, match="OVRTX"):
        harness_observer.read_observer(
            env,
            SimpleNamespace(paths={}, cameras={}),
            cfg.benchmark_render,
        )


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


def test_observer_reattaches_once_per_export(monkeypatch):
    from sensetwin.envs.sim2real_bench import harness_observer as observer

    renderer = SimpleNamespace(export_epoch=1)
    env = SimpleNamespace(cfg=SimpleNamespace(sensors=SimpleNamespace(views=["scene"])))
    products = SimpleNamespace(paths={"scene": "/product"})
    calls = []
    monkeypatch.setattr(observer, "stage_renderer", lambda *_: renderer)
    monkeypatch.setattr(observer, "attach_observer_products", lambda r, p: calls.append(r.export_epoch))
    monkeypatch.setattr(observer, "render_observer", lambda *_: {})
    for epoch in (1, 1, 2, 2):
        renderer.export_epoch = epoch
        observer.read_observer(env, products, None)
    assert calls == [1, 2]


def test_capture_step_separates_physical_jaw_6d_from_contact_aux(tmp_path, monkeypatch):
    from sensetwin.envs.sensed import jaw_forces_6d
    from sensetwin.envs.sim2real_bench import collector_capture
    from sensetwin.envs.sim2real_bench.collector_hdf5 import EpisodeCapture
    from sensetwin.envs.sim2real_bench.collector_hdf5_sensors import write_sensors

    monkeypatch.setattr(
        "sensetwin.envs.pointcloud_capture.capture_pointclouds",
        lambda *a, **kw: [SimpleNamespace(points=np.zeros((8, 6), dtype=np.float32))],
    )
    true_jaw_6d = np.array([[-3.5, 0.4, 1.2, 3.6, -0.3, 1.1]], dtype=np.float32)
    env = SimpleNamespace(
        num_envs=1,
        scene={},
        task=SimpleNamespace(robot_mode="franka_robotiq"),
        read_state_action=lambda idx: (np.zeros(9, dtype=np.float32), np.zeros(8, dtype=np.float32)),
        context=lambda idx: SimpleNamespace(fill_fraction=0.72),
        jaw_forces_6d=lambda: true_jaw_6d,
    )
    assert np.allclose(jaw_forces_6d(env), true_jaw_6d)

    capture = EpisodeCapture(contract={"state_mode": "real8"})
    image = np.zeros((1, 16, 16, 3), dtype=np.uint8)
    sensed = {"camera:scene": {"values": image}, "camera:wrist": {"values": image}}
    collector_capture.capture_step(
        env,
        capture,
        sensed,
        peak_pair=9.8,
        peak_pad={"left": 3.74, "right": 3.77},
        speed=0.45,
        activity=0.85,
        step=0,
        pc_points=8,
        record_tactile=False,
    )

    h5_path = tmp_path / "clean_jaw6d.h5"
    with h5py.File(h5_path, "w") as hf:
        ep = hf.create_group("episode_0000")
        write_sensors(ep, capture, np.zeros((1, 64, 16, 1), dtype=np.float32), np.array([0.0]))

    with h5py.File(h5_path, "r") as hf:
        sens = hf["episode_0000"]["observation.sensors"]
        saved_jaw = sens["force:jaw_6d"]["values"][:]
        saved_aux = sens["diagnostics:contact_aux"]["values"][:]
        assert saved_jaw.shape == (1, 6)
        assert np.allclose(saved_jaw[0], true_jaw_6d[0])
        assert saved_aux.shape == (1, 5)
        assert np.allclose(saved_aux[0], [3.77, 9.8, 0.45, 0.85, 0.72], atol=1e-6)
