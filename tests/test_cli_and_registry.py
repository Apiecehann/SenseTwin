"""Verify SenseTwin task registry, SenseTwin-Bench 26 tasks, robot profiles, policy configs, and CLI entry points."""
from __future__ import annotations

import subprocess
import sys

import pytest

from sensetwin.envs.audio_physical.catalog import TASKS as AUDIO_CATALOG_TASKS
from sensetwin.envs.registry import LEGACY_TASK_ALIASES, registration, task_ids
from sensetwin.envs.sim2real_bench import TRACK_NAMES, all_tasks, tasks_by_track
from sensetwin.paths import CONFIGS_DIR, REPO_ROOT
from sensetwin.robots.profiles import ROBOTS


def test_task_registry_exposes_clean_sensetwin_ids_and_excludes_charger() -> None:
    ids = task_ids()
    assert len(ids) >= 15
    assert all(
        tid.startswith(("SenseTwin-", "3d_", "tac_", "aud_", "omni_"))
        for tid in ids
    )
    assert not any("Charger" in tid for tid in ids)
    assert {"tac_06_credit_card_pos", "3d_01_buzz_wire"} <= set(ids)
    for expected in (
        "SenseTwin-PegInsert-v0",
        "SenseTwin-DrawerCycle-v0",
        "SenseTwin-HingeDoor-v0",
        "SenseTwin-CubePlate-v0",
        "SenseTwin-MoveCup-v0",
        "SenseTwin-HangMug-v0",
    ):
        assert expected in ids


def test_sensetwin_bench_26_tasks_across_four_tracks() -> None:
    tasks = all_tasks()
    by_track = tasks_by_track()
    assert set(by_track.keys()) == set(TRACK_NAMES)
    assert len(by_track["geometric"]) == 7
    assert len(by_track["tactile"]) == 7
    assert len(by_track["acoustic"]) == 7
    assert len(by_track["omni"]) == 5
    assert len(tasks) == 26


def test_legacy_osl_aliases_resolve_cleanly() -> None:
    for old_id, new_id in LEGACY_TASK_ALIASES.items():
        assert registration(old_id).task_id == new_id


def test_audio_catalog_task_ids_all_resolve() -> None:
    for name, definition in AUDIO_CATALOG_TASKS.items():
        resolved = registration(definition.task_id)
        assert registration(resolved.task_id) == resolved, name
    assert "OSL-AudioPush-Warp-v0" not in {
        definition.task_id for definition in AUDIO_CATALOG_TASKS.values()
    }


def test_calibrated_robot_profiles_registered() -> None:
    for r in (
        "franka_robotiq_gelsight",
        "franka_robotiq_xense",
        "flexiv_rizon4_gelsight",
        "flexiv_rizon4_xense",
        "aloha_vx300s",
        "aloha_vx300s_gelsight",
        "aloha_vx300s_xense",
    ):
        assert r in ROBOTS


def test_policy_yaml_configs_exist_and_parse() -> None:
    from sensetwin.learning.policies import read_model_config

    for name in (
        "state_act.yaml",
        "vision_act.yaml",
        "vision_3d_act.yaml",
        "visuo_tactile_act.yaml",
        "full_multisensory_act.yaml",
        "diffusion_unet.yaml",
        "dp3_pointcloud.yaml",
        "multimodal_ode.yaml",
        "vla_wam_multirate.yaml",
        "pi05_vision.yaml",
        "pi05_vision_delta_eef.yaml",
    ):
        p = CONFIGS_DIR / "policies" / name
        assert p.is_file()
        parsed = read_model_config(p)
        assert parsed.model in (
            "act",
            "dp",
            "pi05",
            "dp3",
            "ode",
            "vla_wam",
        )


@pytest.mark.parametrize(
    "script_name",
    [
        "setup_env.py",
        "bench.py",
        "collect.py",
        "train.py",
        "eval.py",
        "deploy_real.py",
        "collect_real.py",
        "calibrate_handeye.py",
        "run_task.py",
        "render_video.py",
        "dub_audio.py",
    ],
)
def test_cli_script_help_exits_zero(script_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script_name), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"{script_name} --help failed:\n{proc.stderr}"
    assert "usage:" in proc.stdout.lower()
    if script_name in ("eval.py", "deploy_real.py", "run_task.py"):
        assert "--chunk-execute-steps" in proc.stdout


def test_chunk_execute_steps_requires_run_task_checkpoint() -> None:
    from sensetwin.runtime.runner.run_task_args import parser, resolve_arguments

    args = parser("test").parse_args(
        ["--controller", "zero", "--chunk-execute-steps", "2"]
    )

    assert resolve_arguments(args) == 3
