"""Verify SenseTwin task registry, legacy aliases, robot profiles, and CLI `--help` entry points."""
from __future__ import annotations

import subprocess
import sys

import pytest

from sensetwin.envs.registry import LEGACY_TASK_ALIASES, registration, task_ids
from sensetwin.paths import CONFIGS_DIR, REPO_ROOT
from sensetwin.robots.profiles import ROBOTS


def test_task_registry_exposes_clean_sensetwin_ids_and_excludes_charger() -> None:
    ids = task_ids()
    assert len(ids) >= 15
    assert all(tid.startswith("SenseTwin-") for tid in ids)
    assert not any("Charger" in tid for tid in ids)
    for expected in (
        "SenseTwin-PegInsert-v0",
        "SenseTwin-DrawerCycle-v0",
        "SenseTwin-HingeDoor-v0",
        "SenseTwin-CubePlate-v0",
        "SenseTwin-MoveCup-v0",
        "SenseTwin-HangMug-v0",
    ):
        assert expected in ids


def test_legacy_osl_aliases_resolve_cleanly() -> None:
    for old_id, new_id in LEGACY_TASK_ALIASES.items():
        assert registration(old_id).task_id == new_id


def test_calibrated_robot_profiles_registered() -> None:
    for r in ("franka_robotiq_gelsight", "franka_robotiq_xense", "aloha_vx300s", "aloha_vx300s_gelsight"):
        assert r in ROBOTS


def test_policy_yaml_configs_exist() -> None:
    for name in (
        "state_act.yaml",
        "vision_act.yaml",
        "vision_3d_act.yaml",
        "visuo_tactile_act.yaml",
        "full_multisensory_act.yaml",
        "diffusion_unet.yaml",
    ):
        assert (CONFIGS_DIR / "policies" / name).is_file()


@pytest.mark.parametrize(
    "script_name",
    ["setup_env.py", "collect.py", "train.py", "eval.py", "run_task.py", "render_video.py", "dub_audio.py"],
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
