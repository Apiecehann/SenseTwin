"""Per-substep contact refresh reads the v3 accessors, not retired class slots.

The rule has to read the state and control Newton is stepping with. IsaacLab v3
keeps both behind ``get_state_0()`` / ``get_control()`` and no longer exposes
``_state_0`` or ``_control``, so a descriptor that reached for those slots would
fail on the first step of a bulb episode.
"""

from __future__ import annotations

import pytest

from sensetwin.sim.backends import newton_contact_substeps


class _State:
    def __init__(self) -> None:
        self.cleared = 0
        self.force = 0

    def clear_forces(self) -> None:
        self.cleared += 1
        self.force = 0


class _Pipeline:
    def __init__(self) -> None:
        self.collided: list[object] = []

    def collide(self, state: object, contacts: object) -> None:
        self.collided.append(state)


def _manager(*, single_state: bool = True, substeps: int = 2):
    state = _State()
    control = object()
    contacts = object()
    calls: list[tuple[object, object, object, object, float, int]] = []

    class Fake:
        _use_single_state = single_state
        _needs_collision_pipeline = True
        _num_substeps = substeps
        _solver_dt = 0.004
        _contacts = contacts
        _collision_pipeline = _Pipeline()
        _state_force_callbacks = [lambda s: setattr(s, "force", s.force + 3)]

        @staticmethod
        def _apply_staged_body_forces(s):
            s.force = 7

        @classmethod
        def _run_solver_substeps(cls, passed):
            raise AssertionError("original body must not run in this test")

        @staticmethod
        def _step_solver(a, b, c, d, dt):
            calls.append((a, b, c, d, dt, a.force))

        @classmethod
        def get_state_0(cls):
            return state

        @classmethod
        def get_control(cls):
            return control

    return Fake, state, control, contacts, calls


def test_each_substep_after_the_first_refreshes_contacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake, state, control, contacts, calls = _manager()
    monkeypatch.setattr(
        newton_contact_substeps,
        "resolve_symbol",
        lambda name: (fake, "fake"),
    )
    original = fake.__dict__["_run_solver_substeps"]

    with newton_contact_substeps.refresh_contacts_per_substep():
        fake._run_solver_substeps(contacts)

    assert fake._collision_pipeline.collided == [state]
    assert calls == [(state, state, control, contacts, 0.004, 10)] * 2
    assert state.cleared == 2
    assert fake.__dict__["_run_solver_substeps"] is original


def test_a_two_state_solver_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    fake, *_ = _manager(single_state=False)
    monkeypatch.setattr(
        newton_contact_substeps,
        "resolve_symbol",
        lambda name: (fake, "fake"),
    )

    with newton_contact_substeps.refresh_contacts_per_substep():
        with pytest.raises(RuntimeError, match="single-state solver"):
            fake._run_solver_substeps(None)
