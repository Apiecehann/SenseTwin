"""Check strict admission without stepping or synthesizing audio."""

import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import all_tasks, run_one, strict_audio
from sensetwin.envs.sim2real_bench.aud01_liquid import Liquid
from sensetwin.sensors.audio.audio_sensor import AUDIO_KIND
from sensetwin.sim.upstream import resolve_symbol
from tests.envs.test_benchmark_audio_preview import _Sensor
from sensetwin.envs.sim2real_bench.benchmark_config import benchmark_cfg
from sensetwin.envs.sim2real_bench.benchmark_scene import _entities


@pytest.fixture(autouse=True)
def cleanup_scene_callbacks(monkeypatch, request):
    """This setup never starts the model that consumes scene callbacks."""
    manager = resolve_symbol("NewtonManager")[0]
    register = manager.register_callback

    def track(*args, **kwargs):
        handle = register(*args, **kwargs)
        request.addfinalizer(handle.deregister)
        return handle

    monkeypatch.setattr(manager, "register_callback", track)


def missing(ctx):
    return None


def water(task):
    spec = task.sample_episode(np.random.default_rng(42), 0, 42)
    poses = spec.entity_poses
    return Liquid(
        "cpu", np.array(poses["kettle"]), np.array(poses["mug"][:3]),
        spec.params["pre_fill_ml"],
    )


def check_source(task, scene, env):
    ctx = NS(scene=scene, time_s=0., on_contact_substep=None)
    if "kettle" in scene:
        ctx.continuum_water = water(task)
    strict_audio.start(env, ctx, task)


def check_setup(task):
    cfg = benchmark_cfg(task, device="cpu", include_cameras=False)
    mic, = cfg.sensors.audio_entries()
    assert mic.microphone_model == "empirical_reference"
    sensors = {
        f"audio_{s.name}": NS(cfg=s) for s in cfg.sensors.audio_entries()
    }
    env = NS(cfg=cfg, scene=sensors)
    sensor = _Sensor()
    sensor.cfg = AUDIO_KIND.build(strict_audio._sensor(env).cfg)
    env.scene["audio_mic"] = sensor
    env.sim = NS(get_physics_step_count=lambda: 0)
    scene = _entities(task, 0)
    print(task.task_id, sorted(scene))
    check_source(task, scene, env)


def rejection(key):
    return {
        "aud_01": "supply LiquidCalibration",
        "aud_03": "supply independent losses",
        "aud_05": "Instrument measurements",
    }.get(key[:6], "verified work")


@pytest.mark.parametrize("key", sorted(all_tasks()))
def test_strict_setup(monkeypatch, capsys, key):
    args = ["run_one", key, "--headless", "--strict-audio"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        run_one.main()
    assert error.value.code == 2
    assert "--strict-audio: expected one argument" in capsys.readouterr().err
    args.append(f"{__name__}:missing")
    task = run_one.resolve(run_one.options())
    assert task.strict_calibration is missing
    assert task.timed_waypoints
    try:
        with pytest.raises(ValueError, match=rejection(key)) as result:
            check_setup(task)
    except FileNotFoundError as error:
        from sensetwin.envs.sim2real_bench.d05_flower_assets import SCAN_DIR

        assert key == "3d_05_tulip_vase"
        assert error.filename == str(SCAN_DIR / "rose_scan.obj")
        print(key, "missing scene asset", error.filename)
        return
    print(key, [pair[0] for pair in task.contact_pairs], result.value)
