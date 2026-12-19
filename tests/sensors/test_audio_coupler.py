"""The audio coupler's configuration and its two sub-step hooks.

The hooks are checked against fakes because the real ones launch Warp kernels on a live model; what is under test is the
order of the calls and the fact that the load meter reads the state the solve produced.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from sensetwin.sensors.tactile.backends import newton_audio_coupler  # noqa: E402


def _physics() -> Any:
    from sensetwin.sim.upstream import resolve_symbol

    NewtonCfg = resolve_symbol("NewtonCfg")[0]
    MJWarpSolverCfg = resolve_symbol("MJWarpSolverCfg")[0]
    return NewtonCfg(
        solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, nconmax=400),
        num_substeps=4,
    )


def test_configure_builds_the_proxy_coupling_and_is_idempotent() -> None:
    physics = _physics()

    configured = newton_audio_coupler.configure(physics, iterations=48)

    solver_cfg = configured.solver_cfg
    assert type(solver_cfg).__name__ == "CouplerProxyCfg"
    assert solver_cfg.entries[0].name == "rigid"
    assert solver_cfg.entries[1].name == "soft"
    assert solver_cfg.entries[1].all_particles is True
    assert solver_cfg.entries[1].include_static_shapes is True
    assert solver_cfg.entries[1].solver_cfg.iterations == 48
    assert solver_cfg.entries[1].solver_cfg.particle_enable_self_contact is True
    assert solver_cfg.proxies[0].collision_pipeline is None
    assert solver_cfg.proxies[0].bodies == ["*"]
    assert newton_audio_coupler.audio_physics_matches(configured) is True
    assert newton_audio_coupler.configure(configured) is configured


def test_the_manager_declares_the_audio_seam() -> None:
    manager = newton_audio_coupler.manager_class()

    assert manager._audio_soft is True
    assert manager.__name__ == newton_audio_coupler.MANAGER_CLASS_NAME


def test_the_before_hook_writes_springs_before_the_step(monkeypatch: Any) -> None:
    """``clear_forces`` first: the coupler distributes whatever the top-level state holds."""
    manager = newton_audio_coupler.manager_class()
    calls: list[str] = []
    monkeypatch.setattr(
        newton_audio_coupler,
        "launch_attachments",
        lambda binding, state: calls.append("attach"),
    )
    monkeypatch.setattr(
        newton_audio_coupler,
        "apply_attachment_forces",
        lambda binding, state: calls.append("particle"),
    )
    monkeypatch.setattr(
        newton_audio_coupler,
        "resolve_symbol",
        lambda name: (SimpleNamespace(_collision_pipeline=None, _contacts=None), "fake"),
    )
    state = SimpleNamespace(clear_forces=lambda: calls.append("clear"))
    manager.audio_binding = object()

    manager._before_coupled_step(state, 0.001)

    assert calls == ["clear", "attach", "particle"]


def test_the_after_hook_reads_the_solved_state(monkeypatch: Any) -> None:
    """The load meter must read the state the solve produced, not the one it was handed."""
    manager = newton_audio_coupler.manager_class()
    from sensetwin.sim.backends import newton_contact_snapshot as snapshot

    captured = []
    monkeypatch.setattr(
        snapshot, "capture_solved_contacts",
        lambda before, dt, **kwargs:
        captured.append((before, dt, kwargs["state_post"])))
    seen: list[Any] = []
    monkeypatch.setattr(
        newton_audio_coupler,
        "launch_tool_load",
        lambda binding, state_in, state_out, dt, model: seen.append(
            (state_in, state_out, dt, model)
        ),
    )
    monkeypatch.setattr(manager, "get_model", classmethod(lambda cls: "model"))
    manager.audio_binding = object()
    state_in, state_out = object(), object()

    manager._after_coupled_step(state_in, state_out, 0.002)

    assert captured == [(state_in, 0.002, state_out)]
    assert seen == [(state_in, state_out, 0.002, "model")]
