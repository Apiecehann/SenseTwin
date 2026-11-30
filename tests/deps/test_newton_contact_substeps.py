"""Contact refresh order and lifetime (docs/01-dependencies §14)."""

from types import SimpleNamespace

import pytest

from deps import newton_contact_substeps


def manager_fixture(monkeypatch):
    events = []
    state = SimpleNamespace(clear_forces=lambda: events.append("clear"))

    class Manager:
        _use_single_state = True
        _needs_collision_pipeline = True
        _num_substeps = 3
        _solver_dt = 1.0 / 6000
        _state_0 = state
        _control = object()
        _contacts = object()
        _collision_pipeline = SimpleNamespace(
            collide=lambda *args: events.append("collide")
        )

        @classmethod
        def _run_solver_substeps(cls, contacts):
            events.append("original")

        @classmethod
        def _step_solver(cls, before, after, control, contacts, dt):
            assert before is after is state
            assert control is cls._control and contacts is cls._contacts
            assert dt == 1.0 / 6000
            events.append("step")

    monkeypatch.setattr(
        newton_contact_substeps, "resolve_symbol", lambda name: (Manager, "fake")
    )
    return Manager, events


def test_refreshes_between_substeps_and_restores_the_original_descriptor(monkeypatch):
    manager, events = manager_fixture(monkeypatch)
    original = manager.__dict__["_run_solver_substeps"]
    with newton_contact_substeps.refresh_contacts_per_substep():
        manager._run_solver_substeps(manager._contacts)
    assert events == [
        "step",
        "clear",
        "collide",
        "step",
        "clear",
        "collide",
        "step",
        "clear",
    ]
    assert manager.__dict__["_run_solver_substeps"] is original
    manager._run_solver_substeps(manager._contacts)
    assert events[-1] == "original"


@pytest.mark.parametrize("field", ["_use_single_state", "_needs_collision_pipeline"])
def test_unsupported_solver_restores_the_scope_on_failure(monkeypatch, field):
    manager, events = manager_fixture(monkeypatch)
    original = manager.__dict__["_run_solver_substeps"]
    setattr(manager, field, False)
    with pytest.raises(RuntimeError, match="single-state solver"):
        with newton_contact_substeps.refresh_contacts_per_substep():
            manager._run_solver_substeps(manager._contacts)
    assert manager.__dict__["_run_solver_substeps"] is original
    assert events == []


def test_scope_restores_after_scene_construction_failure(monkeypatch):
    manager, _ = manager_fixture(monkeypatch)
    original = manager.__dict__["_run_solver_substeps"]
    with pytest.raises(ValueError, match="scene build"):
        with newton_contact_substeps.refresh_contacts_per_substep():
            raise ValueError("scene build")
    assert manager.__dict__["_run_solver_substeps"] is original
