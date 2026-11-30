"""What an evaluation is taken apart with: the signals a run does not need and an analysis does.

A recording holds the state, the actions, the task's observation and the camera frames (`docs/11-recording`), which
is everything the *loop* uses. A question asked afterwards — "how hard were the jaws pressing when it slipped", "what
did the model intend at the step it failed" — is about signals nothing in the loop consumes, and this module is where
they are read off a live run and given to the recording as **diagnostics**:

| Name | What it is | Scope |
|---|---|---|
| `force` | the net contact force on each jaw and on the palm [N] | every environment |
| `plan` | the action chunk a model policy is replaying, and how far into it the run is | the recorded environment |
| `attention` | the share of that chunk's attention each part of the model's memory took | the recorded environment |

Three rules decide what belongs here, and all three are about the file rather than about this module:

* **A diagnostic is not an observation.** Nothing computes from it and no dataset carries it — the conversion reads the
  state, action and observation channels by name (`export.readers.recording`) — so adding one cannot change what a
  policy is trained on. That is the whole reason a diagnostic can be added at all in a study whose independent variable
  is the observation surface.
* **A missing signal is refused, not zeroed.** A diagnostic whose source is not in the scene (`force` on a task with no
  contact sensor) or not in the controller (`plan` under a controller that does not predict) is refused when the run
  starts, because a channel of zeros is indistinguishable from a real measurement of zero — and "the jaws felt nothing"
  is a finding while "the sensor was absent" is not.
* **A channel is declared before it is written**, so a diagnostic's *width* has to be known before the first step. The
  plan is the case that makes this explicit: the controller installs its chunk on its first call, so the width comes
  from the model's own configuration (`chunk_size * action_dim`) rather than from a prediction that has not happened yet.

A source reads the environment, the controller and which environment is being recorded, so this module is the runtime
side of the recording — it is here rather than in :mod:`recording` for the same reason :mod:`runtime.record` is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from sensetwin.learning.recording.schema import ROLE_DIAGNOSTIC, SCOPE_ENVIRONMENT, SCOPE_RECORDED, ChannelSpec
from sensetwin.envs.cfg import CONTACT_SENSOR, HAND_CONTACT_SENSOR

__all__ = [
    "ATTENTION_PREFIX",
    "DIAGNOSTIC_NAMES",
    "DIAGNOSTICS",
    "MODEL_DIAGNOSTICS",
    "Diagnostics",
    "Reading",
]

FORCE_PREFIX: str = "diagnostics/force"
"""Entity path prefix of the contact-force channels."""

PLAN_PREFIX: str = "diagnostics/plan"
"""Entity path prefix of the model's-plan channels."""

ATTENTION_PREFIX: str = "diagnostics/attention"
"""Entity path prefix of the attention channels."""

DIAGNOSTIC_NAMES: tuple[str, ...] = ("force", "plan", "attention", "daily")
"""The diagnostics a run can be asked for, in the order a report lists them."""

MODEL_DIAGNOSTICS: tuple[str, ...] = ("attention",)
"""The diagnostics **only a model** can answer, and the ones a default evaluation narrows around [-].

A run reads `force` from the scene's sensors and `plan` from a checkpoint-backed controller. The tool defaults
to force alone for a scripted or fixture controller, because neither predicts an action chunk. `attention` is a model's own split of its decoder's memory
(`policy.diffusion` has none: its condition is mixed in by FiLM), so a run whose model does not declare one
(`policy.base.ModelPolicyBase.DIAGNOSTICS`) is not asked for it *by default* — while asking for it by name is still the
refusal `Diagnostics.__init__` makes, because that is a run asking for a signal nothing can produce.
"""


@dataclass(frozen=True, slots=True)
class Reading:
    """What one step's diagnostics are read from.

    Attributes:
        env: The built environment, just stepped.
        controller: What the run is driving it with — a model policy for `plan`, anything at all for `force`.
        env_index: The environment whose camera frames are recorded [-]. A diagnostic scoped to the recorded
            environment is this one, so a plan and a video are of the same world.
    """

    env: Any
    controller: Any
    env_index: int = 0

    @property
    def num_envs(self) -> int:
        """Environments in the wave [-]. """
        return int(self.env.num_envs)


def force_channels(reading: Reading) -> tuple[ChannelSpec, ...]:
    """Returns the contact-force channels a task's scene can answer.

    Args:
        reading: The step's context.

    Returns:
        One channel per sensing body group the scene actually built.

    Raises:
        ValueError: If the scene has neither sensor, naming what the force diagnostic needs.
    """
    channels: list[ChannelSpec] = []
    if CONTACT_SENSOR in reading.env.scene.keys():
        names = tuple(f"jaw{i}" for i in range(int(reading.env.jaw_forces().shape[-1])))
        channels.append(
            ChannelSpec(
                path=f"{FORCE_PREFIX}/jaw",
                name="force.jaw",
                role=ROLE_DIAGNOSTIC,
                width=len(names),
                names=names,
                scope=SCOPE_ENVIRONMENT,
            )
        )
    if HAND_CONTACT_SENSOR in reading.env.scene.keys():
        channels.append(
            ChannelSpec(
                path=f"{FORCE_PREFIX}/hand",
                name="force.hand",
                role=ROLE_DIAGNOSTIC,
                width=1,
                names=("palm",),
                scope=SCOPE_ENVIRONMENT,
            )
        )
    if not channels:
        raise ValueError(
            f"the 'force' diagnostic needs a contact sensor in the scene, and this task's sensor block declared "
            f"neither {CONTACT_SENSOR!r} nor {HAND_CONTACT_SENSOR!r}; see `docs/02-tasks` §13 for the entries a sheet "
            f"states"
        )
    return tuple(channels)


def read_force(reading: Reading) -> dict[str, np.ndarray]:
    """Reads the contact-force channels, for every environment.

    Three numbers per environment per step is nothing, and a force that only ever existed for the world being watched
    could not be compared across the wave — which is the comparison an evaluation is for.

    Args:
        reading: The step's context.

    Returns:
        Channel path to ``(environments, width)`` magnitudes [N].
    """
    values: dict[str, np.ndarray] = {}
    if CONTACT_SENSOR in reading.env.scene.keys():
        values[f"{FORCE_PREFIX}/jaw"] = _host(reading.env.jaw_forces())
    if HAND_CONTACT_SENSOR in reading.env.scene.keys():
        values[f"{FORCE_PREFIX}/hand"] = _host(reading.env.hand_forces())
    return values


def plan_channels(reading: Reading) -> tuple[ChannelSpec, ...]:
    """Returns the channels a model policy's plan can answer.

    The width comes from the **model's configuration**, not from a prediction: the schema is written before the first
    step and the controller has nothing installed on its first call, so a width read off a chunk would not exist yet.

    Args:
        reading: The step's context.

    Returns:
        The chunk's channel and the cursor's, both of the recorded environment.

    Raises:
        ValueError: If the controller does not predict a chunk, naming what the plan diagnostic needs.
    """
    controller = reading.controller
    config = getattr(getattr(controller, "model", None), "config", None)
    chunk_size = getattr(config, "chunk_size", None)
    action_dim = getattr(config, "action_dim", None)
    if chunk_size is None or action_dim is None:
        raise ValueError(
            "the 'plan' diagnostic needs a controller that predicts a chunk of a known length, and this run's "
            "controller does not; it is a model policy's own plan (policy.adapter.ModelController.config), and a "
            "scripted expert has a phase schedule instead"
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
    """Reads the recorded environment's plan and which step of it the row's action came from.

    The cursor a controller holds counts the steps it has *emitted*, so after a step it is one past the action taken —
    and the action in the row beside this one is the action taken, which is chunk index ``cursor - 1``. Recording the
    cursor itself would put the plan one step out of step with the states it is being compared to, which is the one
    error a plan diagnostic exists to make visible.

    Args:
        reading: The step's context.

    Returns:
        Channel path to the recorded environment's values: the whole chunk flattened, and the step of it that was used.

    Raises:
        RuntimeError: If the controller has not predicted yet, or its cursor is not one a step could have left behind —
            which would mean this is being read outside the loop, before an action was taken.
    """
    controller = reading.controller
    plan = controller.plan(reading.env_index)
    cursor = controller.plan_cursor(reading.env_index)
    if plan is None or cursor is None:
        raise RuntimeError(
            "the 'plan' diagnostic was read before the model was asked for a chunk; it is read after the step that "
            "consumed one"
        )
    chunk = int(plan.shape[0])
    if not 1 <= int(cursor) <= chunk:
        raise RuntimeError(
            f"the plan's cursor is {cursor} after a step, which is not the 1..{chunk} a step leaves behind; the "
            f"diagnostic is read after the action has been taken, and the value recorded is the index it came from"
        )
    return {
        f"{PLAN_PREFIX}/action": _host(plan).reshape(-1),
        f"{PLAN_PREFIX}/cursor": np.asarray([int(cursor) - 1], dtype=np.float64),
    }


def attention_channels(reading: Reading) -> tuple[ChannelSpec, ...]:
    """Returns the channels a model's attention can answer: one per part of its memory.

    The groups come from the model's configuration and not from a forward pass — the memory is two tokens and one group
    per camera (`policy.act.ACT.attention_groups`) — so the channel is declared before the first step, when no attention
    exists yet.

    Args:
        reading: The step's context.

    Returns:
        One channel, holding a share per memory group.

    Raises:
        ValueError: If the controller does not expose an attention split, naming what the diagnostic needs.
    """
    controller = reading.controller
    groups = tuple(getattr(controller, "attention_groups", lambda: ())())
    if not groups:
        raise ValueError(
            "the 'attention' diagnostic needs a model that can say what its decoder attended to, and this run's "
            "controller does not; it is a model policy's own split (policy.act.ACT.attention_shares), and a scripted "
            "expert has nothing to attend with"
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
    """Reads the recorded environment's attention shares.

    Args:
        reading: The step's context.

    Returns:
        Channel path to one share per memory group, in the order the model named them.

    Raises:
        RuntimeError: If the model has not predicted yet, which cannot happen after a step and would mean the diagnostic
            is being read before the loop.
    """
    shares = reading.controller.attention_shares()
    if shares is None:
        raise RuntimeError(
            "the 'attention' diagnostic was read before the model answered a chunk; it is read after the step that "
            "consumed one, and only when the run turned capturing on"
        )
    return {f"{ATTENTION_PREFIX}/share": np.asarray(list(shares.values()), dtype=np.float64)}


def _host(values: Any) -> np.ndarray:
    """Returns a tensor or array as a float64 numpy array on the host.

    Args:
        values: Anything with a ``detach``/``to`` chain (a torch tensor) or an array.

    Returns:
        The values.
    """
    detach = getattr(values, "detach", None)
    if callable(detach):
        values = detach().to("cpu").numpy()
    return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class _Source:
    """One diagnostic: what it declares, and how it is read."""

    channels: Callable[[Reading], tuple[ChannelSpec, ...]]
    read: Callable[[Reading], dict[str, np.ndarray]]


from sensetwin.sim.runtime.daily_diagnostics import channels as daily_channels, read as read_daily

DIAGNOSTICS: Mapping[str, _Source] = {
    "force": _Source(channels=force_channels, read=read_force),
    "plan": _Source(channels=plan_channels, read=read_plan),
    "attention": _Source(channels=attention_channels, read=read_attention),
    "daily": _Source(channels=daily_channels, read=read_daily),
}
"""The diagnostics a run can be asked for, by name."""


class Diagnostics:
    """Reads a run's diagnostics every control step, and declares them to a recording.

    Args:
        env: The built environment.
        controller: What the run is driving it with.
        names: Diagnostic names, from :data:`DIAGNOSTIC_NAMES`. Empty reads nothing.
        env_index: The environment whose camera frames are recorded [-]; a diagnostic scoped to the recorded
            environment is that one.

    Raises:
        ValueError: If a name is not one of :data:`DIAGNOSTIC_NAMES`, naming the ones that are; or if a source cannot
            read this run, naming what it needs — which is why this is built *before* the loop rather than discovered in
            the middle of a collection. The one thing it turns on rather than checks is the model's attention capture:
            the weights are the largest thing a decoder computes, so a run that records them is a run that has to ask.
    """

    def __init__(self, env: Any, controller: Any = None, names: Sequence[str] = (), *, env_index: int = 0) -> None:
        unknown = [str(name) for name in names if str(name) not in DIAGNOSTICS]
        if unknown:
            raise ValueError(
                f"unknown diagnostic(s) {unknown}; this repository reads {list(DIAGNOSTIC_NAMES)} "
                f"(docs/11-recording §8)"
            )
        self.reading = Reading(env=env, controller=controller, env_index=int(env_index))
        self.names: tuple[str, ...] = tuple(str(name) for name in names)
        self.channels: tuple[ChannelSpec, ...] = tuple(
            channel for name in self.names for channel in DIAGNOSTICS[name].channels(self.reading)
        )
        if controller is not None and hasattr(controller, "capture_attention"):
            # Declared and read only if asked for, because a decoder that keeps its weights pays for them on every
            # forward pass and a training loop never wants them at all.
            controller.capture_attention = "attention" in self.names

    def __bool__(self) -> bool:
        """Whether this run reads any diagnostic at all."""
        return bool(self.names)

    def read(self) -> dict[str, np.ndarray]:
        """Reads every diagnostic for the step that has just been taken.

        Returns:
            Channel path to its values, ready for
            :meth:`recording.recorder.RunRecorder.log_diagnostics`.
        """
        values: dict[str, np.ndarray] = {}
        for name in self.names:
            values.update(DIAGNOSTICS[name].read(self.reading))
        return values
