"""Collection and evaluation use the force-capable pad coupling."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from scripts.collect_setup import _configure_task as configure_collection
from scripts.eval_setup import _configure_regular_task
from sensetwin.envs.cube_plate.cfg import CubePlateCfg
from sensetwin.sensors.tactile.backends.newton_pad import (
    PAD_COUPLING_PROXY,
)


@pytest.mark.parametrize(
    "controller, steps, expected",
    [
        ("auto", None, ("audio_collide", 540)),
        ("audio_collide", None, ("audio_collide", 540)),
        ("auto", 300, ("audio_collide", 300)),
        ("uniform_push", None, ("uniform_push", 300)),
        ("uniform_push", 520, ("uniform_push", 520)),
    ],
)
def test_collide_collection_horizon(controller, steps, expected):
    from scripts.collect_args import resolve_controller_and_horizon

    task = "SenseTwin-Sonic-Collide-v0"
    assert resolve_controller_and_horizon(task, controller, steps) == expected


def _args() -> SimpleNamespace:
    return SimpleNamespace(
        renderer="newton_warp",
        scenery="lab-real2sim",
        robot="franka_panda",
        controller="default",
        depth_profile="clean",
        width=64,
        height=48,
        no_wrist=False,
        no_second_scene=False,
        no_tactile=False,
        no_audio=False,
        tactile_width=32,
        tactile_height=24,
        audio_material="plastic_hard_2",
        audio_mechanism="impact",
        audio_prompt="smoke",
        audio_renderer=None,
        dub_audio=False,
        max_steps=540,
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


def test_pbr_rejects_unsupported_task() -> None:
    args = _args()
    args.audio_renderer = "pbr"

    with pytest.raises(ValueError, match="requires task.*Sonic-Collide"):
        configure_collection(args, "SenseTwin-CubePlate-v0", 1)


def test_pbr_rejects_disabled_audio_and_accepts_postprocessing() -> None:
    args = _args()
    args.audio_renderer = "pbr"
    args.no_audio = True
    with pytest.raises(ValueError, match="cannot be combined with --no-audio"):
        configure_collection(args, "SenseTwin-Sonic-Collide-v0", 1)

    args.no_audio = False
    args.dub_audio = True
    from scripts.collect_args import validate_audio_renderer
    validate_audio_renderer(args, "SenseTwin-Sonic-Collide-v0")
    assert args.audio_renderer == "pbr"


def test_pbr_preserves_task_audio_and_enables_contacts(monkeypatch) -> None:
    from sensetwin.envs import registry
    from sensetwin.sensors import presets
    from sensetwin.sensors.kinds import SensorCfg

    left = SensorCfg(name="left", kind="audio", role="observe",
                     renderer="pbr")
    right = SensorCfg(name="right", kind="audio", role="observe",
                      renderer="pbr")
    cfg = CubePlateCfg()
    cfg.sensors.entries = (left, right)
    calls = []

    def preset(**kwargs):
        calls.append(kwargs)
        return (SensorCfg(name="scene", kind="camera", role="observe"),)

    monkeypatch.setattr(registry, "load_cfg", lambda _task: lambda: cfg)
    monkeypatch.setattr(presets, "lab_real2sim_entries", preset)
    args = _args()
    args.audio_renderer = "pbr"

    configured = configure_collection(args, "SenseTwin-Sonic-Collide-v0", 1)

    assert calls[0]["include_audio"] is False
    assert configured.sensors.audio_entries() == (left, right)
    contacts = configured.sensors.automatic_contacts
    assert contacts.capture_radius_m == pytest.approx(0.01)
    assert contacts.graph_normal_drift_deg == pytest.approx(10.0)
    assert callable(configured.terminations.success.func)
    horizon = 540 * configured.sim.dt * configured.decimation
    assert configured.episode.length_s > horizon


def test_unmeasured_task_omits_scalar_audio(monkeypatch) -> None:
    from sensetwin.envs import registry
    from sensetwin.sensors import presets
    from sensetwin.sensors.kinds import SensorCfg

    cfg = CubePlateCfg()
    mic = SensorCfg(name="mic", kind="audio", role="observe")
    calls = []

    def preset(**kwargs):
        calls.append(kwargs)
        return (mic,) if kwargs["include_audio"] else ()

    monkeypatch.setattr(registry, "load_cfg", lambda _task: lambda: cfg)
    monkeypatch.setattr(presets, "lab_real2sim_entries", preset)
    args = _args()
    del args.audio_renderer

    configured = configure_collection(args, "SenseTwin-CubePlate-v0", 1)

    assert calls[0]["include_audio"] is False
    assert configured.sensors.audio_entries() == ()
    assert configured.sensors.automatic_contacts is None


@pytest.mark.parametrize("renderer", ["auto", "pbr"])
def test_pbr_always_captures_substeps_with_configurable_capacity(
        monkeypatch, renderer) -> None:
    from sensetwin.envs import registry
    from sensetwin.sensors import presets
    from sensetwin.sensors.kinds import SensorCfg

    cfg = CubePlateCfg()
    calls = []
    monkeypatch.setattr(registry, "load_cfg", lambda _task: lambda: cfg)
    monkeypatch.setattr(presets, "lab_real2sim_entries",
                        lambda **kwargs: calls.append(kwargs) or ())
    args = _args()
    args.audio_renderer = renderer
    args.substep_forces = False
    configured = configure_collection(args, "SenseTwin-Sonic-Collide-v0", 1)
    assert configured.sensors.automatic_contacts.capture_substeps is True
    args.substep_forces = True
    args.substep_force_capacity = 1234
    configured = configure_collection(args, "SenseTwin-Sonic-Collide-v0", 1)
    assert configured.sensors.automatic_contacts.capture_substeps is True
    assert configured.sensors.automatic_contacts.substep_force_capacity == 1234


def test_substep_forces_cli_requires_pbr() -> None:
    from scripts.collect_args import validate_audio_renderer

    args = _args()
    args.audio_renderer = "worldsonus"
    args.substep_forces = True
    with pytest.raises(ValueError, match="requires PBR"):
        validate_audio_renderer(args, "SenseTwin-Sonic-Collide-v0")


def test_uniform_push_collection_uses_original_controller() -> None:
    from sensetwin.envs.controllers.uniform_push import UniformPushController
    from scripts.collect_setup import _controller

    args = _args()
    args.controller = "uniform_push"

    assert isinstance(_controller(args), UniformPushController)


def test_collection_rejects_tactile_before_building_env(
    monkeypatch: Any,
    tmp_path: Any,
) -> None:
    from sensetwin.envs import registry
    from sensetwin.envs.audio_motion.cfg import CollideCfg
    from sensetwin.sensors import presets
    from sensetwin.sensors.kinds import SensorCfg
    from scripts.collect_setup import prepare_collection

    args = _args()
    args.task = "SenseTwin-Sonic-Collide-v0"
    args.out = tmp_path
    args.num_envs = 1
    args.episodes = 1
    env_builds = []

    def forbidden_env_build(_canonical):
        env_builds.append(_canonical)
        raise AssertionError("environment must not be built")

    monkeypatch.setattr(registry, "register_all", lambda: ())
    monkeypatch.setattr(registry, "load_cfg", lambda _task: CollideCfg)
    monkeypatch.setattr(registry, "load_env", forbidden_env_build)
    monkeypatch.setattr(
        presets,
        "lab_real2sim_entries",
        lambda **_kwargs: (
            SensorCfg(
                name="injected_pad",
                kind="tactile",
                bind="panda_hand",
                pad="gelsight",
            ),
        ),
    )

    with pytest.raises(ValueError, match="tactile sensor 'injected_pad'"):
        prepare_collection(args)

    assert env_builds == []
