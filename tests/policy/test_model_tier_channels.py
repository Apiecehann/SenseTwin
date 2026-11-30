"""The named channels a model reads and the one its actions are served on.

A checkpoint records which observation channels it was trained on and which space its answers are in, and the seam
honours both by name: the columns it asked for, in its own order, and the coding the environment's action term undoes.
Neither is a shape, which is why every refusal here is asserted by the message that names it.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from _model_tier_scene import _FakeEnv, _FakeModel, _FakeObservationManager  # noqa: E402
from policy import ModelController  # noqa: E402


# ------------------------------------------------------------------ the channels a model reads


class _TermObservationManager(_FakeObservationManager):
    """Publishes named terms per group and serves each channel as its own column number.

    Channel ``k`` of a group's row is ``k``, which is what makes the selection below arithmetic: a model handed the
    wrong columns reads the wrong numbers in a tensor of exactly the right width.
    """

    def __init__(
        self, dims: dict[str, int], num_envs: int, terms: dict[str, tuple[tuple[str, int], ...]]
    ) -> None:
        super().__init__(dims, num_envs)
        self.active_terms = {name: [term for term, _ in pairs] for name, pairs in terms.items()}
        self.group_obs_term_dim = {name: [(width,) for _, width in pairs] for name, pairs in terms.items()}
        self.group_obs_concatenate = {name: True for name in terms}

    def compute_group(self, name: str) -> torch.Tensor:
        self.computed.append(name)
        row = torch.arange(self.dims[name], dtype=torch.float32)
        return row.reshape(1, -1).expand(self.num_envs, -1).clone()


class _TermEnv(_FakeEnv):
    """An environment that publishes named terms: the layout a model's own channel names are read against."""

    def __init__(self, num_envs: int = 2) -> None:
        from tasks.spec import ObservationGroup, ObservationKind, ObservationSpec

        terms = {"policy": (("joint_pos", 2), ("cube_pos", 2)), "privileged": (("contact", 2),)}
        dims = {"policy": 4, "privileged": 2}
        super().__init__(num_envs=num_envs, dims=dims)
        self.observation_manager = _TermObservationManager(dims, num_envs, terms)
        self.spec = type(
            "Spec",
            (),
            {
                "observations": ObservationSpec(
                    groups=tuple(
                        ObservationGroup(
                            name=name,
                            kind=ObservationKind.STATE,
                            dim=dims[name],
                            terms=tuple(term for term, _ in pairs),
                        )
                        for name, pairs in terms.items()
                    )
                )
            },
        )()


class _NamedModel(_FakeModel):
    """A model that says which channels it was trained on, as a checkpoint does."""

    def __init__(self, names: tuple[str, ...], chunk: int = 1, action_dim: int = 4) -> None:
        super().__init__(chunk=chunk, action_dim=action_dim)
        self.observation_names = tuple(names)


def test_a_model_is_handed_the_channels_it_was_trained_on_and_not_the_group_around_them() -> None:
    """The group is a run's observation surface; the model reads a named selection of it, in its own order.

    This is what lets a policy be trained on proprioception alone while the object's pose sits in the same row: the
    columns it asked for are the ones it gets, and the row is a ramp so the arithmetic is the assertion.
    """
    env = _TermEnv()
    model = _NamedModel(("policy.cube_pos.1", "policy.joint_pos.0"))
    ModelController(model, groups=("policy",)).act(env)
    handed = model.seen[0]["policy"]
    assert tuple(handed.shape) == (2, 2), "two channels, not the group's four"
    assert float(handed[0, 0]) == pytest.approx(3.0), "the second channel of the second term"
    assert float(handed[0, 1]) == pytest.approx(0.0), "the first channel of the first term, in the model's own order"


def test_a_model_that_reads_two_groups_has_each_narrowed_to_its_own_channels() -> None:
    """One selection per group, and the groups stay in the declared order the model's input was built in."""
    env = _TermEnv()
    model = _NamedModel(("policy.cube_pos.1", "privileged.contact.1"))
    ModelController(model, groups=("policy", "privileged")).act(env)
    assert float(model.seen[0]["policy"][0, 0]) == pytest.approx(3.0)
    assert float(model.seen[0]["privileged"][0, 0]) == pytest.approx(1.0)


def test_a_channel_the_run_does_not_publish_is_refused_by_name() -> None:
    """Two orders of the same channels are one width, so the names are the only thing that says which is which."""
    env = _TermEnv()
    model = _NamedModel(("policy.cube_pos.2",))
    with pytest.raises(ValueError, match="does not publish"):
        ModelController(model, groups=("policy",)).act(env)


def test_a_channel_from_a_group_the_model_is_not_declared_with_is_refused() -> None:
    """A group list is part of a model's identity: a channel from another group has no row to be read out of."""
    env = _TermEnv()
    model = _NamedModel(("privileged.contact.0",))
    with pytest.raises(ValueError, match="not in the groups this run declares"):
        ModelController(model, groups=("policy",)).act(env)


def test_a_model_that_names_no_channels_is_handed_the_whole_group() -> None:
    """A model built by hand names nothing, and the whole group is what it was built for."""
    env = _TermEnv()
    model = _FakeModel(chunk=1, action_dim=4)
    ModelController(model, groups=("policy",)).act(env)
    assert tuple(model.seen[0]["policy"].shape) == (2, 4)


# ------------------------------------------------------------------ the action channel


class _JointEnv(_FakeEnv):
    """An environment whose arm channel codes its targets, the way the franka task's action term does.

    Three arm channels and one command channel, with ``target = offset + scale * a`` on the arm and the command
    carried through - which is `JointPositionAction(scale=0.5, use_default_offset=True)` plus the gripper's width
    channel, at a size a test can do arithmetic on.
    """

    def __init__(self, num_envs: int = 2, offset: float = -2.0, scale: float = 0.5) -> None:
        from types import SimpleNamespace

        super().__init__(num_envs=num_envs, dims={"policy": 5})
        self.offset = float(offset)
        self.scale = float(scale)
        self.spec = SimpleNamespace(action=SimpleNamespace(arm_dim=3))
        self.clips: list[float | None] = []

    def arm_channel_actions(self, targets: torch.Tensor, *, clip: float | None = None) -> torch.Tensor:
        self.clips.append(clip)
        action = (targets - self.offset) / self.scale
        return action if clip is None else action.clamp(-clip, clip)


class _JointModel(_FakeModel):
    """A model that says its answers are absolute joint targets, which is what a checkpoint records."""

    space = "joint"
    representation = "absolute"


def test_a_joint_space_model_is_served_the_channel_its_targets_code_to() -> None:
    """The model's answer is a target and the environment reads a channel, so the coding is undone on the way in.

    This is the defect the whole seam exists for: served verbatim, a target ``q`` reached the term as the channel
    ``a`` and the run commanded ``offset + scale * q`` - a pose the policy never asked for, which on this task is
    twenty-eight centimetres of joint error and an evaluation that reads zero for every layout.
    """
    env = _JointEnv(offset=-2.0, scale=0.5)
    model = _JointModel(chunk=1, action_dim=4)
    action = ModelController(model).act(env)
    assert float(action[0, 0]) == pytest.approx((10.0 + 2.0) / 0.5), "the arm channels carry the coding, not the target"
    assert float(action[0, 3]) == pytest.approx(10.0), "the gripper's channel is its own target and is not touched"
    assert env.clips == [None], "the term does not clip, so a model's answers are not clipped either"


def test_the_served_channel_is_the_inverse_of_the_terms_own_arithmetic() -> None:
    """A round trip: the target the model answered is what the term resolves the emitted channel back to."""
    env = _JointEnv(offset=0.37, scale=2.0)
    model = _JointModel(chunk=1, action_dim=4)
    action = ModelController(model).act(env)
    resolved = env.offset + env.scale * action[:, :3]
    assert torch.allclose(resolved, torch.full((2, 3), 10.0)), "the term resolves the channel to the model's target"


def test_a_model_that_does_not_say_what_space_its_actions_are_in_is_served_verbatim() -> None:
    """A model built by hand is not a checkpoint, and the runtime's own controllers emit the channel directly."""
    env = _JointEnv()
    model = _FakeModel(chunk=1, action_dim=4)
    action = ModelController(model).act(env)
    assert float(action[0, 0]) == pytest.approx(10.0), "an undeclared space is the channel itself"
    assert env.clips == [], "nothing was asked of the environment's map"


def test_an_end_effector_model_is_refused_by_name() -> None:
    """A tool pose is not a joint angle: serving one needs the task's inverse kinematics, not a reshape."""
    env = _JointEnv()
    model = _JointModel(chunk=1, action_dim=4)
    model.space = "ee"
    with pytest.raises(ValueError, match="inverse kinematics"):
        ModelController(model).act(env)


def test_a_relative_dataset_is_refused_by_name() -> None:
    """A relative action is an offset from its chunk's reference state, which is not in the chunk."""
    env = _JointEnv()
    model = _JointModel(chunk=1, action_dim=4)
    model.representation = "relative"
    with pytest.raises(ValueError, match="relative"):
        ModelController(model).act(env)


def test_a_joint_space_model_needs_an_environment_that_says_what_its_channel_means() -> None:
    """An environment that cannot say is one whose channel the seam would have to guess."""
    with pytest.raises(ValueError, match="arm_channel_actions"):
        ModelController(_JointModel(chunk=1, action_dim=4)).act(_FakeEnv())
