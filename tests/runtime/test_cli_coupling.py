"""Collection and evaluation use the force-capable pad coupling."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from scripts.collect_setup import _configure_task as configure_collection
from scripts.eval_setup import _configure_regular_task
from sensetwin.envs.cube_plate.cfg import CubePlateCfg
from sensetwin.sensors.tactile.backends.newton_pad import (
    PAD_COUPLING_PROXY,
)


def _args() -> SimpleNamespace:
    return SimpleNamespace(
        renderer="newton_warp",
        scenery="lab-real2sim",
        robot="franka_panda",
        depth_profile="clean",
        width=64,
        height=48,
        no_wrist=False,
        no_second_scene=False,
        tactile_width=32,
        tactile_height=24,
    )


def test_regular_eval_uses_proxy_pad_coupling(
    monkeypatch: Any,
) -> None:
    from sensetwin.sensors import presets

    monkeypatch.setattr(
        presets,
        "lab_real2sim_entries",
        lambda **_kwargs: (),
    )
    cfg = CubePlateCfg()

    configured = _configure_regular_task(_args(), cfg, 1)

    assert configured.sensors.pad_coupling == PAD_COUPLING_PROXY
    assert configured.sensors.force_observe is True


def test_collection_uses_proxy_pad_coupling(
    monkeypatch: Any,
) -> None:
    from sensetwin.envs import registry
    from sensetwin.sensors import presets

    args = _args()
    args.no_tactile = False
    args.no_audio = False
    args.audio_material = "plastic_hard_2"
    args.audio_mechanism = "impact"
    args.audio_prompt = "smoke"
    monkeypatch.setattr(
        registry,
        "load_cfg",
        lambda _task: CubePlateCfg,
    )
    monkeypatch.setattr(
        presets,
        "lab_real2sim_entries",
        lambda **_kwargs: (),
    )

    configured = configure_collection(
        args,
        "SenseTwin-CubePlate-v0",
        1,
    )

    assert configured.sensors.pad_coupling == PAD_COUPLING_PROXY
    assert configured.sensors.force_observe is True
