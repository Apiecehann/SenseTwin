"""Declare and read optional live-run diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sensetwin.learning.recording.schema import ChannelSpec
from sensetwin.runtime.daily_diagnostics import (
    channels as daily_channels,
)
from sensetwin.runtime.daily_diagnostics import read as read_daily
from sensetwin.runtime.diagnostics_sources import (
    ATTENTION_PREFIX,
    FORCE_PREFIX,
    PLAN_PREFIX,
    Reading,
    attention_channels,
    force_channels,
    plan_channels,
    read_attention,
    read_force,
    read_plan,
)

__all__ = [
    "ATTENTION_PREFIX",
    "DIAGNOSTIC_NAMES",
    "DIAGNOSTICS",
    "MODEL_DIAGNOSTICS",
    "Diagnostics",
    "Reading",
]

DIAGNOSTIC_NAMES: tuple[str, ...] = (
    "force",
    "plan",
    "attention",
    "daily",
)
MODEL_DIAGNOSTICS: tuple[str, ...] = ("attention",)


@dataclass(frozen=True, slots=True)
class _Source:
    """One diagnostic's channel declaration and reader."""

    channels: Callable[[Reading], tuple[ChannelSpec, ...]]
    read: Callable[[Reading], dict[str, np.ndarray]]


DIAGNOSTICS: Mapping[str, _Source] = {
    "force": _Source(force_channels, read_force),
    "plan": _Source(plan_channels, read_plan),
    "attention": _Source(attention_channels, read_attention),
    "daily": _Source(daily_channels, read_daily),
}


class Diagnostics:
    """Read selected diagnostics every step and declare their schema."""

    def __init__(
        self,
        env: Any,
        controller: Any = None,
        names: Sequence[str] = (),
        *,
        env_index: int = 0,
    ) -> None:
        unknown = _unknown_names(names)
        if unknown:
            raise ValueError(
                f"unknown diagnostic(s) {unknown}; this repository "
                f"reads {list(DIAGNOSTIC_NAMES)} "
                f"(docs/11-recording 8)"
            )
        self.reading = Reading(
            env=env,
            controller=controller,
            env_index=int(env_index),
        )
        self.names = tuple(str(name) for name in names)
        self.channels = tuple(
            channel
            for name in self.names
            for channel in DIAGNOSTICS[name].channels(self.reading)
        )
        _configure_capture(controller, self.names)

    def __bool__(self) -> bool:
        """Whether this run reads any diagnostic."""
        return bool(self.names)

    def read(self) -> dict[str, np.ndarray]:
        """Reads every selected diagnostic after a step."""
        values: dict[str, np.ndarray] = {}
        for name in self.names:
            values.update(DIAGNOSTICS[name].read(self.reading))
        return values


def _unknown_names(names: Sequence[str]) -> list[str]:
    return [
        str(name)
        for name in names
        if str(name) not in DIAGNOSTICS
    ]


def _configure_capture(
    controller: Any,
    names: Sequence[str],
) -> None:
    if controller is None or not hasattr(
        controller,
        "capture_attention",
    ):
        return
    # Attention weights cost memory on every forward pass, so capture only
    # when this run explicitly selected the attention diagnostic.
    controller.capture_attention = "attention" in names
