"""IsaacLab v3 runtime contracts used by SenseTwin."""

from __future__ import annotations

import importlib
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from sensetwin.sim.backends import newton_capture
from sensetwin.sim.install.pins import pin_for


def test_warp_root_registration_is_exact_and_idempotent(
    monkeypatch: Any,
) -> None:
    from isaaclab_experimental.envs.frontend import WarpFrontend
    from sensetwin.sim.upstream import register_warp_roots

    monkeypatch.setattr(WarpFrontend, "WARP_ROOT_PREFIXES", ("upstream",))

    assert register_warp_roots("sensetwin", "sensetwin") == (
        "upstream",
        "sensetwin",
    )
    assert register_warp_roots("sensetwin") == (
        "upstream",
        "sensetwin",
    )


def test_cube_plate_cfg_is_compatible_with_registered_source() -> None:
    from isaaclab_experimental.envs.frontend import WarpFrontend
    from sensetwin.envs.cube_plate.cfg import CubePlateCfg
    from sensetwin.sim.upstream import register_warp_roots

    register_warp_roots("sensetwin")

    assert WarpFrontend.check_compatibility(CubePlateCfg()) is None


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required to construct the manager environment",
)
def test_manager_environment_stays_kitless_in_subprocess() -> None:
    script = textwrap.dedent(
        """
        import json
        import sys
        from types import SimpleNamespace

        from scripts.collect_setup import _configure_task
        from sensetwin.envs.registry import load_env, register_all

        register_all()
        args = SimpleNamespace(
            renderer="newton_warp",
            scenery="lab-real2sim",
            robot="franka_robotiq_gelsight",
            depth_profile="clean",
            width=8,
            height=6,
            no_wrist=True,
            no_second_scene=True,
            no_tactile=True,
            no_audio=True,
            tactile_width=4,
            tactile_height=3,
            audio_material="plastic_hard_2",
            audio_mechanism="impact",
            audio_prompt="smoke",
        )
        task = "SenseTwin-CubePlate-v0"
        env = load_env(task)(cfg=_configure_task(args, task, 1))
        forbidden = ("omni", "carb", "isaacsim")
        result = {name: name in sys.modules for name in forbidden}
        env.close()
        print("KITLESS_RESULT=" + json.dumps(result))
        """
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert completed.returncode == 0, completed.stderr
    result_line = next(
        line
        for line in completed.stdout.splitlines()
        if line.startswith("KITLESS_RESULT=")
    )
    assert result_line == (
        'KITLESS_RESULT={"omni": false, "carb": false, '
        '"isaacsim": false}'
    )


def _capture_manager() -> type:
    class CaptureManager:
        calls: list[tuple[type, Any]] = []

        @classmethod
        def _capture_graph(cls, capture_target: Any) -> str:
            cls.calls.append((cls, capture_target))
            return "graph"

    return CaptureManager


def _prepare_capture(monkeypatch: Any) -> None:
    fake_warp = ModuleType("fake_warp")
    fake_warp.ScopedCapture = object()  # type: ignore[attr-defined]
    monkeypatch.setattr(newton_capture, "_APPLIED", None)
    monkeypatch.setattr(newton_capture, "_ORIGINAL", None)
    monkeypatch.setattr(newton_capture, "_WARP", fake_warp)
    monkeypatch.setattr(newton_capture, "_PLAIN_CAPTURE", None)


def test_capture_wrapper_calls_v3_capture_graph(
    monkeypatch: Any,
) -> None:
    _prepare_capture(monkeypatch)
    manager = _capture_manager()
    target = lambda: None

    assert newton_capture.patch(manager) == (
        "CaptureManager._capture_graph",
    )
    assert manager._capture_graph(target) == "graph"
    assert manager.calls == [(manager, target)]


def test_capture_wrapper_repins_coupled_manager(
    monkeypatch: Any,
) -> None:
    _prepare_capture(monkeypatch)
    module = ModuleType("fake_coupled_manager")
    manager = _capture_manager()
    original = manager._capture_graph.__func__
    module.NewtonCoupledMJWarpVBDManager = type(
        "NewtonCoupledMJWarpVBDManager",
        (manager,),
        {},
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        newton_capture,
        "_KEEP_ITS_OWN_WINDOW",
        (module.__name__, "NewtonCoupledMJWarpVBDManager"),
    )

    newton_capture.patch(manager)
    coupled = module.NewtonCoupledMJWarpVBDManager

    assert coupled.__dict__["_capture_graph"].__func__ is original


def test_relaxed_window_reads_device_from_v3_stream(
    monkeypatch: Any,
) -> None:
    seen: list[Any] = []

    class Capture:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.args = args
            self.kwargs = kwargs

        def __enter__(self) -> Capture:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    class Scope:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: Any) -> None:
            return None

    fake_warp = SimpleNamespace(
        CaptureMode=SimpleNamespace(RELAXED="relaxed"),
        ScopedStream=lambda *_args, **_kwargs: Scope(),
        get_device=lambda value: seen.append(value) or value,
        synchronize_device=lambda _device: None,
    )
    monkeypatch.setattr(newton_capture, "_WARP", fake_warp)
    monkeypatch.setattr(newton_capture, "_PLAIN_CAPTURE", Capture)
    monkeypatch.setattr(newton_capture, "_OPEN", False)
    monkeypatch.setattr(
        newton_capture,
        "_open_stream",
        lambda _device: ("stream", 1),
    )
    monkeypatch.setattr(newton_capture, "_close_stream", lambda *_args: None)
    window = newton_capture._RelaxedWindow(
        stream=SimpleNamespace(device="cuda:0"),
    )

    window.__enter__()
    window.__exit__(None, None, None)

    assert seen == ["cuda:0"]


def test_dependency_pins_follow_v3_contracts() -> None:
    assert pin_for("isaaclab_ppisp").specifier == "==0.3.1"
    assert pin_for("isaaclab_ppisp").editable.endswith(
        "isaaclab_ppisp"
    )
    assert pin_for("newton").specifier == "==1.6.1"
    assert pin_for("ovrtx").specifier == "==0.6.0.1791947691"
    assert pin_for("ovstage").specifier == "==0.3.0.1791986420"
    assert pin_for("isaaclab_newton").extras == ()
    assert pin_for("isaaclab_ov").extras == ()
    assert pin_for("isaaclab_visualizers").extras == ()


def test_all_declared_upstream_symbols_resolve() -> None:
    from sensetwin.sim.upstream import resolve_upstream

    resolved = resolve_upstream()

    assert {
        name: location
        for name, location in resolved.items()
        if location.startswith("UNRESOLVED")
    } == {}


def test_all_registered_task_config_modules_import() -> None:
    from sensetwin.envs.registry import TASKS

    for registration in TASKS.values():
        module_name, _, attribute = registration.cfg_entry.partition(":")
        module = importlib.import_module(module_name)
        assert getattr(module, attribute)


def test_ovrtx_backend_imports_against_v3() -> None:
    from isaaclab_ov.renderers.ovrtx_renderer_cfg import (
        OVRTXRendererCfg,
    )
    from sensetwin.sim.backends.ovrtx_renderer import (
        MultiViewOVRTXRenderer,
    )

    assert OVRTXRendererCfg.__name__ == "OVRTXRendererCfg"
    assert MultiViewOVRTXRenderer.__name__ == "MultiViewOVRTXRenderer"


def test_ovrtx_publishes_native_rgbd() -> None:
    from sensetwin.sensors.vision.renderers import renderer_spec

    assert renderer_spec("ovrtx").data_types == ("rgb", "depth")
