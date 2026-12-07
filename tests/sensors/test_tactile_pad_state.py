"""The pad backends read the physics state through the pinned manager's accessor.

IsaacLab v3 keeps the state on the manager's backend and hands it out through
``get_state_0()``/``get_state_1()``; the class-level ``_state_0`` the pad and
soft-audio backends were written against does not exist on this stack. These
checks pin the accessor, because the failure was silent: ``place_pads`` read
``None`` and seated nothing, and the gel stayed at the builder's pose.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from sensetwin.sensors.tactile.backends import newton_pad


class _State:
    def __init__(self) -> None:
        self.particle_q = SimpleNamespace(shape=(8,))
        self.body_q = SimpleNamespace(numpy=lambda: [])
        self.particle_qd = SimpleNamespace(zero_=lambda: None)
        self.body_f = SimpleNamespace()


class _Pad:
    follows = True
    attach = "carried"

    def __init__(self) -> None:
        self.name = "pad_left"
        self.world = 0
        self.offset = 0
        self.count = 4
        self.seated: list[Any] = []
        self.carried: list[Any] = []
        self.followed: list[Any] = []

    def place(self, state: Any) -> bool:
        self.seated.append(state)
        return True

    def carry(self, state: Any) -> None:
        self.carried.append(state)

    def follow(self, state: Any) -> bool:
        self.followed.append(state)
        return True


def _manager(monkeypatch: pytest.MonkeyPatch, state: _State) -> dict[str, bool]:
    seen = {"forward": False}

    def forward() -> None:
        seen["forward"] = True

    manager = type(
        "FakeNewtonManager",
        (),
        {
            "get_state_0": classmethod(lambda cls: state),
            "forward": classmethod(lambda cls: forward()),
        },
    )
    monkeypatch.setattr(newton_pad, "resolve_symbol", lambda _name: (manager,))
    return seen


def test_place_pads_seats_from_the_managers_own_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _State()
    seen = _manager(monkeypatch, state)
    pad = _Pad()
    monkeypatch.setattr(newton_pad, "_REGISTRY", {"pad_left": (pad,)})
    monkeypatch.setattr(newton_pad, "_PLACED", set())

    assert newton_pad.place_pads(verify=False) == 1
    assert pad.seated == [state]
    assert seen["forward"] is True


def test_follow_pads_carries_from_the_managers_own_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _State()
    _manager(monkeypatch, state)
    pad = _Pad()
    monkeypatch.setattr(newton_pad, "_REGISTRY", {"pad_left": (pad,)})
    monkeypatch.setattr(
        newton_pad,
        "_PLACED",
        {("pad_left", 0)},
    )

    assert newton_pad.follow_pads() == 1
    assert pad.carried == [state]
    assert pad.followed == [state]
