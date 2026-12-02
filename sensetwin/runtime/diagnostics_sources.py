"""Read force, plan, and attention diagnostics from a live run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sensetwin.envs.cfg import CONTACT_SENSOR, HAND_CONTACT_SENSOR
from sensetwin.learning.recording.schema import (
    ROLE_DIAGNOSTIC,
    SCOPE_ENVIRONMENT,
    SCOPE_RECORDED,
    ChannelSpec,
)

FORCE_PREFIX: str = "diagnostics/force"
PLAN_PREFIX: str = "diagnostics/plan"
ATTENTION_PREFIX: str = "diagnostics/attention"


@dataclass(frozen=True, slots=True)
class Reading:
    """The live sources one diagnostic read may use."""

    env: Any
    controller: Any
    env_index: int = 0

    @property
    def num_envs(self) -> int:
        """Environments in the wave."""
        return int(self.env.num_envs)


def force_channels(reading: Reading) -> tuple[ChannelSpec, ...]:
    """Returns the contact-force channels the scene can answer."""
    channels = list(
        filter(
            None,
            (
                _jaw_channel(reading),
                _hand_channel(reading),
            ),
        )
    )
    if not channels:
        raise ValueError(
            f"the 'force' diagnostic needs a contact sensor in the "
            f"scene, and this task's sensor block declared neither "
            f"{CONTACT_SENSOR!r} nor {HAND_CONTACT_SENSOR!r}; see "
            f"`docs/02-tasks` 13 for the entries a sheet states"
        )
    return tuple(channels)


def _jaw_channel(reading: Reading) -> ChannelSpec | None:
    if CONTACT_SENSOR not in reading.env.scene.keys():
        return None
    width = int(reading.env.jaw_forces().shape[-1])
    names = tuple(f"jaw{i}" for i in range(width))
    return ChannelSpec(
        path=f"{FORCE_PREFIX}/jaw",
        name="force.jaw",
        role=ROLE_DIAGNOSTIC,
        width=width,
        names=names,
        scope=SCOPE_ENVIRONMENT,
    )


def _hand_channel(reading: Reading) -> ChannelSpec | None:
    if HAND_CONTACT_SENSOR not in reading.env.scene.keys():
        return None
    return ChannelSpec(
        path=f"{FORCE_PREFIX}/hand",
        name="force.hand",
        role=ROLE_DIAGNOSTIC,
        width=1,
        names=("palm",),
        scope=SCOPE_ENVIRONMENT,
    )


def read_force(reading: Reading) -> dict[str, np.ndarray]:
    """Reads contact-force channels for every environment."""
    values: dict[str, np.ndarray] = {}
    if CONTACT_SENSOR in reading.env.scene.keys():
        values[f"{FORCE_PREFIX}/jaw"] = _host(
            reading.env.jaw_forces()
        )
    if HAND_CONTACT_SENSOR in reading.env.scene.keys():
        values[f"{FORCE_PREFIX}/hand"] = _host(
            reading.env.hand_forces()
        )
    return values


def plan_channels(reading: Reading) -> tuple[ChannelSpec, ...]:
    """Returns a model controller's plan channels."""
    controller = reading.controller
    config = getattr(getattr(controller, "model", None), "config", None)
    chunk_size = getattr(config, "chunk_size", None)
    action_dim = getattr(config, "action_dim", None)
    if chunk_size is None or action_dim is None:
        raise ValueError(
            "the 'plan' diagnostic needs a controller that predicts "
            "a chunk of a known length, and this run's controller "
            "does not; it is a model policy's own plan "
            "(policy.adapter.ModelController.config), and a scripted "
            "expert has a phase schedule instead"
        )
    return (
        ChannelSpec(
            path=f"{PLAN_PREFIX}/action",
            name="plan.action",
            role=ROLE_DIAGNOSTIC,
            width=int(chunk_size) * int(action_dim),
            scope=SCOPE_RECORDED,
        ),
        ChannelSpec(
            path=f"{PLAN_PREFIX}/cursor",
            name="plan.cursor",
            role=ROLE_DIAGNOSTIC,
            width=1,
            names=("step_in_chunk",),
            scope=SCOPE_RECORDED,
        ),
    )


def read_plan(reading: Reading) -> dict[str, np.ndarray]:
    """Reads the recorded environment's current plan and cursor."""
    controller = reading.controller
    plan = controller.plan(reading.env_index)
    cursor = controller.plan_cursor(reading.env_index)
    if plan is None or cursor is None:
        raise RuntimeError(
            "the 'plan' diagnostic was read before the model was "
            "asked for a chunk; it is read after the step that "
            "consumed one"
        )
    chunk = int(plan.shape[0])
    if not 1 <= int(cursor) <= chunk:
        raise RuntimeError(
            f"the plan's cursor is {cursor} after a step, which is "
            f"not the 1..{chunk} a step leaves behind; the diagnostic "
            f"is read after the action has been taken, and the value "
            f"recorded is the index it came from"
        )
    return {
        f"{PLAN_PREFIX}/action": _host(plan).reshape(-1),
        f"{PLAN_PREFIX}/cursor": np.asarray(
            [int(cursor) - 1],
            dtype=np.float64,
        ),
    }


def attention_channels(
    reading: Reading,
) -> tuple[ChannelSpec, ...]:
    """Returns a model's attention-share channels."""
    controller = reading.controller
    groups = tuple(
        getattr(controller, "attention_groups", lambda: ())()
    )
    if not groups:
        raise ValueError(
            "the 'attention' diagnostic needs a model that can say "
            "what its decoder attended to, and this run's controller "
            "does not; it is a model policy's own split "
            "(policy.act.ACT.attention_shares), and a scripted expert "
            "has nothing to attend with"
        )
    return (
        ChannelSpec(
            path=f"{ATTENTION_PREFIX}/share",
            name="attention.share",
            role=ROLE_DIAGNOSTIC,
            width=len(groups),
            names=groups,
            scope=SCOPE_RECORDED,
        ),
    )


def read_attention(reading: Reading) -> dict[str, np.ndarray]:
    """Reads the recorded environment's attention shares."""
    shares = reading.controller.attention_shares()
    if shares is None:
        raise RuntimeError(
            "the 'attention' diagnostic was read before the model "
            "answered a chunk; it is read after the step that "
            "consumed one, and only when the run turned capturing on"
        )
    return {
        f"{ATTENTION_PREFIX}/share": np.asarray(
            list(shares.values()),
            dtype=np.float64,
        )
    }


def _host(values: Any) -> np.ndarray:
    detach = getattr(values, "detach", None)
    if callable(detach):
        values = detach().to("cpu").numpy()
    return np.asarray(values, dtype=np.float64)
