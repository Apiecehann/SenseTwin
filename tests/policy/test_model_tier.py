"""The model policy seam: shapes, groups, replanning and reset, against a fake model.

The adapter is the one place where "a model speaks observations" meets "a run drives an environment", so most of what
can be wrong with it is a *shape* or a *row*: a chunk that does not fit the batch, a model handed a group it was not
built for, a queued action replayed after the environment it describes was reset. All of them step the physics happily
and produce numbers, which is why they are pinned here rather than left to the integration run.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from _model_tier_scene import _FakeEnv, _FakeModel  # noqa: E402
from control import Controller  # noqa: E402
from policy import MODEL_BUILDERS, MODEL_POLICIES, ModelController, ModelPolicy, as_action_chunk, build_model  # noqa: E402


class _ShrinkingModel(_FakeModel):
    """Answers a chunk of two steps, then one of three: a length that moved between plans."""

    def act(self, observation: dict[str, torch.Tensor]) -> torch.Tensor:
        self.chunk = 2 if self.calls == 0 else 3
        return super().act(observation)


def test_a_model_is_anything_that_maps_observations_to_a_chunk() -> None:
    """The protocol is structural, so a plain object with the two methods is a model."""
    assert isinstance(_FakeModel(), ModelPolicy)
    assert not isinstance(object(), ModelPolicy), "the protocol should not match arbitrary objects"


def test_a_single_step_answer_is_read_as_a_chunk_of_one() -> None:
    """A model that speaks one action per environment is not a special case."""
    single = as_action_chunk(torch.zeros((2, 4)), num_envs=2, action_dim=4)
    assert tuple(single.shape) == (2, 1, 4)
    chunk = as_action_chunk(torch.zeros((2, 5, 4)), num_envs=2, action_dim=4)
    assert tuple(chunk.shape) == (2, 5, 4), "a chunk is passed through untouched"


@pytest.mark.parametrize(
    ("actions", "expected"),
    [
        (torch.zeros((2, 5)), "got (2, 5)"),
        (torch.zeros((3, 4)), "got (3, 4)"),
        (torch.zeros((2, 5, 3)), "got (2, 5, 3)"),
        (torch.zeros((4,)), "got (4,)"),
        (torch.zeros((2, 0, 4)), "got (2, 0, 4)"),
    ],
)
def test_a_chunk_that_does_not_fit_the_environment_is_refused_by_name(actions, expected) -> None:
    """The expected shape and the arrived one are both in the message: silently transposed chunks still step."""
    with pytest.raises(ValueError) as error:
        as_action_chunk(actions, num_envs=2, action_dim=4)
    assert expected in str(error.value)


def test_the_adapter_hands_the_model_exactly_the_groups_it_was_declared_with() -> None:
    """The group list is the study's independent variable, so it is an argument rather than a discovery."""
    env = _FakeEnv()
    model = _FakeModel()
    controller = ModelController(model, groups=("privileged",))
    controller.act(env)
    assert list(model.seen[0]) == ["privileged"]
    assert env.observation_manager.computed == ["privileged"], "an undeclared group must not be computed"
    assert controller.groups == ("privileged",)


def test_an_unknown_group_fails_before_the_model_runs() -> None:
    """A group the environment does not publish is a mistake in the run, not something to fall back from."""
    env = _FakeEnv()
    model = _FakeModel()
    with pytest.raises(ValueError, match="declared, not discovered"):
        ModelController(model, groups=("vision",)).act(env)
    assert model.calls == 0


def test_a_model_has_to_be_handed_at_least_one_group() -> None:
    """An empty group list is the one configuration a model can never be trained on."""
    with pytest.raises(ValueError, match="independent variable"):
        ModelController(_FakeModel(), groups=())


def test_the_adapter_replans_once_per_chunk_and_emits_the_rows_in_order() -> None:
    """Open loop over the chunk: seven steps of a three-step model cost three forward passes."""
    env = _FakeEnv()
    model = _FakeModel(chunk=3)
    controller = ModelController(model)
    emitted = [float(controller.act(env)[0, 0]) for _ in range(7)]
    assert model.calls == 3, "the model is asked once per chunk, not once per step"
    assert controller.plans == 3
    assert controller.chunk_size == 3
    assert emitted == [10.0, 11.0, 12.0, 20.0, 21.0, 22.0, 30.0]


def test_a_reset_replans_only_the_environments_it_names() -> None:
    """A reset slice has to re-plan; the rows that were not reset keep the chunk they are in the middle of."""
    env = _FakeEnv(num_envs=2)
    model = _FakeModel(chunk=4)
    controller = ModelController(model)
    controller.act(env)
    controller.act(env)
    controller.reset(torch.tensor([0]))
    action = controller.act(env)
    assert model.resets[-1] is not None, "the model is told about the reset, not only the queue"
    assert float(action[0, 0]) == 20.0, "the reset environment starts a fresh plan"
    assert float(action[1, 0]) == 12.0, "the environment that was not reset stays on row 2 of plan 1"
    assert int(model.seen[-1]["policy"].shape[0]) == 2, "the model is asked for the whole batch and sliced"


def test_a_reset_of_every_environment_replans_all_of_them() -> None:
    """``reset()`` with no ids is the whole batch, which is what the runtime does between episodes."""
    env = _FakeEnv(num_envs=2)
    model = _FakeModel(chunk=4)
    controller = ModelController(model)
    controller.act(env)
    controller.reset()
    action = controller.act(env)
    assert (float(action[0, 0]), float(action[1, 0])) == (20.0, 20.0)
    assert model.calls == 2


def test_a_model_that_changes_its_chunk_length_is_refused() -> None:
    """A queue that changed shape between plans would mis-index every row after it."""
    env = _FakeEnv()
    controller = ModelController(_ShrinkingModel())
    controller.act(env)  # plan 1: two rows
    controller.act(env)  # row 1 of plan 1
    with pytest.raises(ValueError, match="property of the model"):
        controller.act(env)  # plan 2 arrives with three rows


def test_the_adapter_is_a_controller() -> None:
    """This is what lets a model be a run's controller without the runtime knowing about models."""
    assert isinstance(ModelController(_FakeModel()), Controller)


def test_a_declared_model_with_no_builder_is_refused_rather_than_faked() -> None:
    """The vocabulary names ACT, Diffusion Policy and pi0.5; two of the three exist, and ``build_model`` says so."""
    assert "act" in MODEL_POLICIES and "dp" in MODEL_POLICIES and "pi05" in MODEL_POLICIES
    with pytest.raises(NotImplementedError, match="declared model policy"):
        build_model("pi05")
    with pytest.raises(ValueError, match="unknown model policy"):
        build_model("diffusion_policy")
    assert set(MODEL_BUILDERS) <= set(MODEL_POLICIES), "a builder for a name nobody declared is a model nobody asked for"


def test_the_built_model_is_an_act_and_a_model_policy() -> None:
    """``build_model`` hands back a real policy for the one name that has a builder."""
    from policy import ACTConfig, ACTPolicy, Normalizer

    policy = build_model(
        "act",
        config=ACTConfig(observation_dim=6, action_dim=2, chunk_size=4, hidden_dim=8, dim_feedforward=16,
                         encoder_layers=1, decoder_layers=1, nheads=2, latent_dim=2, dropout=0.0),
        normalizer=Normalizer(torch.zeros(6), torch.ones(6), torch.zeros(2), torch.ones(2)),
    )
    assert isinstance(policy, ACTPolicy)
    assert isinstance(policy, ModelPolicy)
