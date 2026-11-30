"""The two diagnostics a run can read, against a fake scene and a fake model.

Neither needs a GPU or an asset cache, which is the point of the sources being functions of an environment and a
controller rather than code inside the run loop: what a diagnostic *declares* and what it *reads* is testable here, and
the only thing the run contributes is calling it once per step.
"""

from __future__ import annotations

import numpy as np
import pytest

from recording.schema import ROLE_DIAGNOSTIC, SCOPE_ENVIRONMENT, SCOPE_RECORDED, ChannelSpec
from runtime.diagnostics import (
    ATTENTION_PREFIX,
    DIAGNOSTIC_NAMES,
    FORCE_PREFIX,
    PLAN_PREFIX,
    Diagnostics,
    Reading,
    attention_channels,
    force_channels,
    plan_channels,
    read_attention,
    read_force,
    read_plan,
)
from tools.run_task import diagnostics_for


class _Scene:
    """A stand-in for the environment's scene: what a diagnostic asks it is which sensors it holds."""

    def __init__(self, *sensors: str) -> None:
        self._sensors = set(sensors)

    def keys(self):
        return list(self._sensors)


class _Env:
    """A fake environment with a scene and the two force accessors the task exposes."""

    def __init__(self, *sensors: str, envs: int = 3, jaws: int = 2) -> None:
        self.scene = _Scene(*sensors)
        self.num_envs = envs
        self._jaws = jaws

    def jaw_forces(self):
        return _Tensor(np.arange(self.num_envs * self._jaws, dtype=np.float64).reshape(self.num_envs, self._jaws) + 1.0)

    def hand_forces(self):
        return _Tensor(np.full((self.num_envs, 1), 7.5))


class _Tensor:
    """The little bit of torch's interface the sources use: a shape, and ``detach().to("cpu").numpy()``."""

    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    @property
    def shape(self) -> tuple[int, ...]:
        return self._values.shape

    def detach(self) -> "_Tensor":
        return self

    def to(self, _device: str) -> "_Tensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._values


class _Model:
    def __init__(self, chunk_size: int = 4, action_dim: int = 3) -> None:
        self.config = type("Config", (), {"chunk_size": chunk_size, "action_dim": action_dim})()


_DEFAULT = object()
"""Sentinel: ``shares=_DEFAULT`` means the fake answers a plausible split, and ``shares=None`` means it has none yet."""


class _Controller:
    """A fake model controller: a queue of chunks, a cursor, and an attention split.

    The cursor counts the steps *emitted*, so after a step it is one past the action taken — which is the state the
    source is read in, and the reason it records ``cursor - 1``.
    """

    def __init__(
        self,
        *,
        envs: int = 3,
        chunk: int = 4,
        action: int = 3,
        installed: bool = True,
        cursor: int = 3,
        shares: dict[str, float] | None | object = _DEFAULT,
        groups: tuple[str, ...] = ("latent", "observation", "camera:wrist"),
    ) -> None:
        self.model = _Model(chunk, action)
        self._queue = (
            np.arange(envs * chunk * action, dtype=np.float64).reshape(envs, chunk, action) if installed else None
        )
        self._cursor = np.full(envs, cursor, dtype=np.int64) if installed else None
        self._groups = groups
        self._shares = {"latent": 0.5, "observation": 0.25, "camera:wrist": 0.25} if shares is _DEFAULT else shares
        self.capture_attention = False

    def plan(self, env_index: int = 0):
        return None if self._queue is None else self._queue[env_index]

    def plan_cursor(self, env_index: int = 0):
        return None if self._cursor is None else int(self._cursor[env_index])

    def attention_groups(self) -> tuple[str, ...]:
        return self._groups

    def attention_shares(self):
        return self._shares


# ------------------------------------------------------------------ the mode's default


def test_the_evaluation_reads_the_diagnostics_and_a_collection_does_not() -> None:
    """An evaluation is the run that gets taken apart afterwards; a collection is demonstrations.

    The default set is the run's, and the one diagnostic that is a *model's* is read only when the model in the run says
    it has one: a scripted expert has no attention to report and neither does a denoising model, so a default that
    included it would refuse to start before the first step (`MODEL_DIAGNOSTICS`).
    """
    assert diagnostics_for("eval", None) == ("force",), "a scripted expert has no predicted action chunk"
    assert diagnostics_for("eval", None, model="act") == ("force", "plan", "attention")
    assert diagnostics_for("eval", None, model="dp") == ("force", "plan")
    assert diagnostics_for("collect", None) == ()
    assert diagnostics_for("smoke", None) == ()
    assert diagnostics_for("collect", ["force"]) == ("force",)
    assert diagnostics_for("eval", ["none"]) == ()
    assert diagnostics_for("eval", ["attention,plan"]) == ("plan", "attention")
    assert diagnostics_for("eval", [",".join(DIAGNOSTIC_NAMES)]) == DIAGNOSTIC_NAMES
    assert diagnostics_for("eval", ["plan,force"]) == ("force", "plan"), "named in the repository's own order"
    assert diagnostics_for("eval", ["attention"], model="dp") == ("attention",), "asked for by name is not narrowed"


def test_an_unknown_diagnostic_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="unknown diagnostic"):
        diagnostics_for("eval", ["torque"])


# ------------------------------------------------------------------ force


def test_the_force_channels_are_the_sensors_the_scene_built() -> None:
    both = force_channels(Reading(_Env("contact", "hand_contact"), None))
    assert [channel.path for channel in both] == [f"{FORCE_PREFIX}/jaw", f"{FORCE_PREFIX}/hand"]
    assert both[0].width == 2 and both[0].names == ("jaw0", "jaw1")
    assert both[0].role == ROLE_DIAGNOSTIC and both[0].scope == SCOPE_ENVIRONMENT

    jaws_only = force_channels(Reading(_Env("contact"), None))
    assert [channel.path for channel in jaws_only] == [f"{FORCE_PREFIX}/jaw"]


def test_a_scene_with_no_contact_sensor_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="needs a contact sensor"):
        force_channels(Reading(_Env(), None))


def test_the_force_is_read_for_every_environment() -> None:
    """Three numbers per environment per step is nothing, and a force for one world cannot be compared across the wave."""
    env = _Env("contact", "hand_contact")
    values = read_force(Reading(env, None, env_index=1))
    np.testing.assert_array_equal(values[f"{FORCE_PREFIX}/jaw"], [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    np.testing.assert_array_equal(values[f"{FORCE_PREFIX}/hand"], np.full((3, 1), 7.5))


# ------------------------------------------------------------------ plan


def test_the_plan_channels_take_their_width_from_the_model_s_configuration() -> None:
    """Not from a prediction: the schema is written before the first step, when no chunk is installed."""
    channels = plan_channels(Reading(_Env("contact"), _Controller(chunk=4, action=3, installed=False), env_index=2))
    assert [channel.path for channel in channels] == [f"{PLAN_PREFIX}/action", f"{PLAN_PREFIX}/cursor"]
    assert channels[0].width == 12, "the chunk flattened, 4 steps x 3 actions"
    assert channels[0].scope == SCOPE_RECORDED and channels[1].scope == SCOPE_RECORDED


def test_the_plan_is_read_for_the_recorded_environment_only() -> None:
    controller = _Controller(envs=3, chunk=4, action=3, cursor=3)
    values = read_plan(Reading(_Env("contact", envs=3), controller, env_index=2))
    np.testing.assert_array_equal(values[f"{PLAN_PREFIX}/action"], controller.plan(2).reshape(-1))
    np.testing.assert_array_equal(values[f"{PLAN_PREFIX}/cursor"], [2.0], "the cursor counts emitted steps, so the action taken is one back")
    assert values[f"{PLAN_PREFIX}/action"].size == 12


def test_a_cursor_that_no_step_could_have_left_behind_is_refused() -> None:
    """The diagnostic is read after the action has been taken, so a cursor of 0 means it is being read outside the loop."""
    with pytest.raises(RuntimeError, match="not the 1..4 a step leaves behind"):
        read_plan(Reading(_Env("contact"), _Controller(cursor=0)))


def test_a_controller_that_does_not_predict_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="needs a controller that predicts"):
        plan_channels(Reading(_Env("contact"), object()))


def test_a_plan_read_before_the_model_was_asked_is_refused() -> None:
    """Which cannot happen after a step, and is a programming error rather than a finding if it does."""
    with pytest.raises(RuntimeError, match="before the model was asked"):
        read_plan(Reading(_Env("contact"), _Controller(installed=False)))


# ------------------------------------------------------------------ attention


def test_the_attention_is_one_channel_of_the_groups_the_model_names() -> None:
    controller = _Controller()
    analysis = Diagnostics(_Env("contact"), controller, ("attention",), env_index=1)
    assert [channel.path for channel in analysis.channels] == [f"{ATTENTION_PREFIX}/share"]
    assert analysis.channels[0].names == ("latent", "observation", "camera:wrist")
    assert analysis.channels[0].scope == SCOPE_RECORDED and analysis.channels[0].width == 3
    values = analysis.read()
    np.testing.assert_allclose(values[f"{ATTENTION_PREFIX}/share"], [0.5, 0.25, 0.25])
    assert float(values[f"{ATTENTION_PREFIX}/share"].sum()) == pytest.approx(1.0)


def test_asking_for_attention_turns_the_model_s_capture_on_and_off() -> None:
    """A decoder that keeps its weights pays for them on every forward pass, so it is asked rather than told."""
    controller = _Controller()
    assert controller.capture_attention is False
    Diagnostics(_Env("contact"), controller, ("attention",))
    assert controller.capture_attention is True
    Diagnostics(_Env("contact"), controller, ("plan",))
    assert controller.capture_attention is False


def test_a_controller_with_nothing_to_attend_with_is_refused() -> None:
    with pytest.raises(ValueError, match="can say what its decoder attended to"):
        Diagnostics(_Env("contact"), object(), ("attention",))
    with pytest.raises(ValueError, match="can say what its decoder attended to"):
        attention_channels(Reading(_Env("contact"), _Controller(groups=())))


def test_an_attention_read_before_the_model_answered_is_refused() -> None:
    with pytest.raises(RuntimeError, match="before the model answered a chunk"):
        read_attention(Reading(_Env("contact"), _Controller(shares=None)))


# ------------------------------------------------------------------ the collector


def test_the_collector_declares_and_reads_the_names_it_was_given() -> None:
    env = _Env("contact", "hand_contact")
    analysis = Diagnostics(env, _Controller(), ("force", "plan"), env_index=1)
    assert analysis, "a run that reads diagnostics says so"
    assert [channel.path for channel in analysis.channels] == [
        f"{FORCE_PREFIX}/jaw",
        f"{FORCE_PREFIX}/hand",
        f"{PLAN_PREFIX}/action",
        f"{PLAN_PREFIX}/cursor",
    ]
    values = analysis.read()
    assert set(values) == {channel.path for channel in analysis.channels}
    assert all(isinstance(value, np.ndarray) for value in values.values())


def test_a_collector_with_no_names_reads_nothing() -> None:
    analysis = Diagnostics(_Env("contact"), None, ())
    assert not analysis
    assert analysis.channels == () and analysis.read() == {}


def test_an_unknown_name_is_refused_before_the_loop() -> None:
    """A diagnostic that cannot be read has to be refused when the run starts, not discovered as zeros mid-collection."""
    with pytest.raises(ValueError, match="unknown diagnostic"):
        Diagnostics(_Env("contact"), None, ("torque",))


def test_a_diagnostic_this_run_cannot_answer_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="needs a contact sensor"):
        Diagnostics(_Env(), None, ("force",))
    with pytest.raises(ValueError, match="needs a controller that predicts"):
        Diagnostics(_Env("contact"), object(), ("plan",))


def test_every_declared_channel_is_a_diagnostic() -> None:
    """The recording's schema refuses anything else, so a source cannot smuggle in a state channel."""
    analysis = Diagnostics(_Env("contact", "hand_contact"), _Controller(), DIAGNOSTIC_NAMES, env_index=0)
    assert all(channel.role == ROLE_DIAGNOSTIC for channel in analysis.channels)
    assert {channel.scope for channel in analysis.channels} == {SCOPE_ENVIRONMENT, SCOPE_RECORDED}
    assert isinstance(analysis.channels[0], ChannelSpec)
