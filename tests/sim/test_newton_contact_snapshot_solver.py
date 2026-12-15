"""Coupled managers export contacts through their rigid entry solver."""
from __future__ import annotations

from types import SimpleNamespace

from sensetwin.sim.backends import newton_contact_snapshot as snapshot
from tests.sim.test_newton_contact_snapshot import (
    _contacts, _read, _recorder, _state, _update_contacts,
)


def test_explicit_rigid_solver_bypasses_unsupported_coupled_solver(
        monkeypatch):
    recorder, manager = _recorder()
    calls = []
    source = _contacts()
    rigid = SimpleNamespace(
        update_contacts=lambda contacts, state:
        _update_contacts(calls, "rigid", source, contacts, state))

    def unsupported(*_args):
        raise NotImplementedError("coupled solver cannot export contacts")

    manager._solver = SimpleNamespace(update_contacts=unsupported)
    state = _state()
    monkeypatch.setattr(snapshot, "resolve_symbol", lambda _name: (manager,))
    snapshot.capture_solved_contacts(state, 0.002, solver=rigid)
    assert calls == [("rigid", recorder.solved, state)]
    assert len(_read(recorder, manager).contacts) == 1
