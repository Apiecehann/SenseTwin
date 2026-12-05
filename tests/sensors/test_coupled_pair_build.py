"""The coupled manager builds its own pair, so v3's two build refusals do not apply.

IsaacLab v3's coupled manager refuses a rigid half that reads Newton's contact buffer and a run that reports
contacts. Both statements describe its own ``_rigid_step`` (which hands that half ``None``) and its own
``_solver`` slot (a placeholder whose ``update_contacts`` raises); this framework's manager overrides both.
The refusals are build errors, so these checks build the pair against fakes rather than paying for a solver.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from sensetwin.sensors.tactile.backends import newton_pad_solver  # noqa: E402


class _Rigid:
    """Stands in for the rigid half's solver class, recording what it was built from."""

    built: list[tuple[Any, Any]] = []

    @classmethod
    def _create_solver(cls, model: Any, cfg: Any) -> Any:
        cls.built.append((model, cfg))
        return cls


class _Soft:
    """Stands in for the soft half's solver class, recording what it was built from."""

    built: list[tuple[Any, Any]] = []

    @classmethod
    def _create_solver(cls, model: Any, cfg: Any) -> Any:
        cls.built.append((model, cfg))
        return cls


class _Manager:
    """The manager slots :func:`newton_pad_solver.manager_class`'s build publishes."""

    _solver = None
    _use_single_state = None
    _needs_collision_pipeline = False
    _supports_rigid_body_force_input = False
    _supports_contact_sensors = True
    _report_contacts = False


def _cfg(*, coupling_mode: str = "two_way", external: bool = True) -> Any:
    """A coupled solver block with both halves replaced by the recorders above."""
    return SimpleNamespace(
        coupling_mode=coupling_mode,
        rigid_solver_cfg=SimpleNamespace(
            class_type=_Rigid,
            use_mujoco_contacts=False,
        ),
        soft_solver_cfg=SimpleNamespace(
            class_type=_Soft,
            integrate_with_external_rigid_solver=external,
        ),
    )


def _built(
    monkeypatch: Any, cfg: Any, *, report: bool = False
) -> tuple[Any, Any]:
    """Builds a fresh subclass against fakes, with v3's two guards live in the base."""
    _Rigid.built.clear()
    _Soft.built.clear()
    manager = _Manager()
    manager._report_contacts = report
    cls = type("_TestManager", (newton_pad_solver.manager_class(),), {})
    monkeypatch.setattr(
        newton_pad_solver, "resolve_symbol", lambda name: (manager,)
    )
    model = SimpleNamespace(particle_count=0, device="cpu")
    cls._build_solver(model, cfg)
    return cls, manager


def test_the_build_accepts_newton_contacts_and_contact_reporting(
    monkeypatch: Any,
) -> None:
    """The combination v3 refuses: ``use_mujoco_contacts=False`` and ``_report_contacts`` set."""
    cfg = _cfg()
    cls, manager = _built(monkeypatch, cfg, report=True)
    assert manager._needs_collision_pipeline is True
    assert manager._use_single_state is False
    assert manager._supports_rigid_body_force_input is True
    assert manager._supports_contact_sensors is True
    assert manager._solver is _Rigid
    assert cls._coupling_mode == "two_way"
    assert manager._pads_carry_per_substep is True
    assert cfg.soft_solver_cfg.rigid_body_particle_contact_buffer_size == 256


def test_the_pair_is_built_from_the_task_s_own_blocks(monkeypatch: Any) -> None:
    """Both halves are created against the finalized model and the block the task stated."""
    cfg = _cfg()
    cls, _ = _built(monkeypatch, cfg)
    assert [built_cfg for _, built_cfg in _Rigid.built] == [
        cfg.rigid_solver_cfg
    ]
    assert [built_cfg for _, built_cfg in _Soft.built] == [
        cfg.soft_solver_cfg
    ]
    assert _Rigid.built[0][0].particle_count == 0
    assert cls._rigid_solver is _Rigid
    assert cls._soft_solver is _Soft


def test_the_build_does_not_delegate_to_the_upstream_build(
    monkeypatch: Any,
) -> None:
    """v3's build is the thing that refuses; it must not be on the path at all."""

    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the upstream build must not run")

    base = newton_pad_solver.manager_class()
    monkeypatch.setattr(base.__mro__[1], "_build_solver", classmethod(refuse))
    cls = type("_TestManager", (base,), {})
    manager = _Manager()
    monkeypatch.setattr(
        newton_pad_solver, "resolve_symbol", lambda name: (manager,)
    )
    cls._build_solver(
        SimpleNamespace(particle_count=0, device="cpu"), _cfg()
    )


def test_an_unknown_coupling_mode_is_refused(monkeypatch: Any) -> None:
    """The mode check the base class makes is kept, because the step dispatches on it."""
    with pytest.raises(ValueError, match="coupling_mode"):
        _built(monkeypatch, _cfg(coupling_mode="sideways"))


def test_a_soft_half_without_external_rigid_integration_is_refused(
    monkeypatch: Any,
) -> None:
    """The base class's second validation, kept for the same reason."""
    with pytest.raises(ValueError, match="external"):
        _built(monkeypatch, _cfg(external=False))
