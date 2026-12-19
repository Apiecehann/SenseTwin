"""Check strict admission without stepping or synthesizing audio."""

import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import all_tasks, run_one, strict_audio
from sensetwin.envs.sim2real_bench.aud01_liquid import Liquid
from sensetwin.envs.sim2real_bench.aud05_strings import Drive
from sensetwin.envs.sim2real_bench.benchmark_config import benchmark_cfg
from sensetwin.envs.sim2real_bench.benchmark_scene import _entities


def missing(ctx):
    return None


def water(task):
    spec = task.sample_episode(np.random.default_rng(42), 0, 42)
    poses = spec.entity_poses
    return Liquid(
        "cpu", np.array(poses["kettle"]), np.array(poses["mug"][:3]),
        spec.params["pre_fill_ml"],
    )


def check_source(task, scene):
    ctx = NS(scene=scene)
    if "kettle" in scene:
        ctx.continuum_water = water(task)
    strict_audio._require_source(ctx)
    Drive(ctx, task.strict_calibration(ctx))


def check_setup(task):
    cfg = benchmark_cfg(task, device="cpu", include_cameras=False)
    sensors = {
        f"audio_{s.name}": NS(cfg=s) for s in cfg.sensors.audio_entries()
    }
    strict_audio._sensor(NS(cfg=cfg, scene=sensors))
    scene = _entities(task, 0)
    print(task.task_id, sorted(scene))
    check_source(task, scene)


def rejection(key):
    if key.startswith(("3d_", "tac_")):
        return "declare one observed Bench mic"
    return {
        "aud_01": "entrainment",
        "aud_03": "independent losses",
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
    with pytest.raises(ValueError, match=rejection(key)) as result:
        check_setup(task)
    print(key, [pair[0] for pair in task.contact_pairs], result.value)
