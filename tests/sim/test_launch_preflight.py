"""Launch preflight validation without starting a runtime."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from sensetwin.sim.preflight import preflight_launch


def test_preflight_checks_a_copy_and_stays_kitless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from isaaclab.app import sim_launcher

    cfg = SimpleNamespace(
        nested=SimpleNamespace(value="original"),
    )

    def validate(copy: Any, _args: Any = None) -> tuple[Any, tuple[str, ...]]:
        copy.nested.value = "changed"
        return SimpleNamespace(has_ovrtx=True), ()

    monkeypatch.setattr(sim_launcher, "validate_launch", validate)

    result = preflight_launch(cfg)

    assert cfg.nested.value == "original"
    assert result.has_ovrtx is True
    assert result.kit_sources == ()
    assert not any(
        name == prefix or name.startswith(f"{prefix}.")
        for name in sys.modules
        for prefix in ("omni", "carb", "isaacsim")
    )


def test_valid_kitless_task_stays_kitless() -> None:
    from sensetwin.envs.cube_plate.cfg import CubePlateCfg

    result = preflight_launch(CubePlateCfg())

    assert result.kit_sources == ()
    assert result.ppisp_version == "0.3.1"
    assert not any(
        name in sys.modules for name in ("omni", "carb", "isaacsim")
    )


def test_valid_ovrtx_task_stays_kitless() -> None:
    from sensetwin.envs.audio_motion.collide import CollideCfg

    result = preflight_launch(CollideCfg())

    assert result.kit_sources == ()
    assert result.has_ovrtx is True
    assert not any(
        name in sys.modules for name in ("omni", "carb", "isaacsim")
    )


def test_missing_ppisp_is_an_explicit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from isaaclab.app import sim_launcher
    import sensetwin.sim.preflight as preflight

    monkeypatch.setattr(
        sim_launcher,
        "validate_launch",
        lambda _cfg, _args=None: (
            SimpleNamespace(has_ovrtx=False),
            (),
        ),
    )
    monkeypatch.setattr(
        preflight.importlib.util,
        "find_spec",
        lambda _name: None,
    )

    with pytest.raises(ImportError, match="isaaclab_ppisp is not installed"):
        preflight_launch(SimpleNamespace(), requires_ppisp=True)


def test_loaded_kit_module_fails_for_kitless_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from isaaclab.app import sim_launcher

    monkeypatch.setitem(sys.modules, "omni.test", ModuleType("omni.test"))
    monkeypatch.setattr(
        sim_launcher,
        "validate_launch",
        lambda cfg, args=None: (SimpleNamespace(has_ovrtx=False), ()),
    )

    with pytest.raises(RuntimeError, match="forbidden Kit module"):
        preflight_launch(SimpleNamespace())


def test_app_backed_camera_accepts_kit_and_runs_validation(monkeypatch):
    from isaaclab.app import sim_launcher

    sensors = SimpleNamespace(renderer_backends=lambda: (SimpleNamespace(name="isaac_rtx"),))
    monkeypatch.setitem(sys.modules, "omni", ModuleType("omni"))
    monkeypatch.setattr(sim_launcher, "validate_launch", lambda cfg, args: (
        SimpleNamespace(has_ovrtx=False), ("IsaacRtxRendererCfg",)
    ))
    result = preflight_launch(SimpleNamespace(sensors=sensors))
    assert result.kit_sources == ("IsaacRtxRendererCfg",)


def test_explicit_kit_launcher_args_accept_loaded_kit(monkeypatch):
    from isaaclab.app import sim_launcher

    monkeypatch.setitem(sys.modules, "omni", ModuleType("omni"))
    monkeypatch.setattr(sim_launcher, "validate_launch", lambda cfg, args: (
        SimpleNamespace(has_ovrtx=False), ("launcher_args.require_kit",)
    ))
    result = preflight_launch(SimpleNamespace(), launcher_args={"require_kit": True})
    assert result.kit_sources == ("launcher_args.require_kit",)
