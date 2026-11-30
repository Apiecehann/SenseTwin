"""The `ACTPolicy` wrapper: the units its loss is computed in, its groups, and the training loop's refusal.

The wrapper is handed raw observations and answers raw actions, so what is measured here is the boundary: that
normalisation is applied once and undone once, that the declared groups keep their order, and that a training
loop asked for a chunk length the model does not answer is refused before its first step.
"""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from policy.act import ACTConfig, act_loss  # noqa: E402
from policy.data import Samples  # noqa: E402
from policy.train import fit  # noqa: E402

from _act_scene import _BATCH, _chunk, _config, _observation, _policy  # noqa: E402


def _samples(config: ACTConfig, *, frames: int = 6, chunk_size: int = 4) -> Samples:
    """Returns one tiny episode of frames, the shape a training loop is handed before it cuts any chunk.

    It is a real :class:`~policy.data.Samples` rather than a stand-in, so a loop that is refused for its chunk length
    is refused by the same code path a run uses, and the refusal cannot depend on the fixture being unusual.
    """
    torch.manual_seed(0)
    return Samples(
        observation=torch.randn(frames, config.observation_dim),
        action=torch.randn(frames, config.action_dim),
        episode=torch.zeros(frames, dtype=torch.int64),
        step=torch.arange(frames, dtype=torch.int64),
        length=torch.tensor([frames], dtype=torch.int64),
        start=torch.tensor([0], dtype=torch.int64),
        observation_names=tuple(f"observation_{index}" for index in range(config.observation_dim)),
        action_names=tuple(f"action_{index}" for index in range(config.action_dim)),
        fps=30.0,
        space="joint",
        representation="absolute",
        chunk_size=int(chunk_size),
        tasks=("move cup",),
    )


# ---------------------------------------------------------------------------- normalisation


def test_the_training_loss_is_computed_in_normalised_units() -> None:
    """Checks that the training loss is computed in normalised units, comparing against a hand-assembled ``act_loss``.

    The wrapper normalises the observation and the chunk before the network sees either, so the loss is in that space.
    Building the comparison from the normalised tensors under the same seed pins the step that is easy to get
    one-sided: normalising the observation but not the actions would leave the L1 in the environment's units against a
    normalised prediction, and it would still train.
    """
    config = _config()
    policy = _policy(config)
    observation = _observation(config, batch=3, seed=2)
    actions, is_pad = _chunk(config, batch=3, seed=4, pad_from=2)
    normalizer = policy.normalizer
    normalized_actions = normalizer.normalize_action(actions)
    assert not torch.equal(normalized_actions, actions), "non-trivial statistics are what make this test mean anything"
    with torch.no_grad():
        torch.manual_seed(6)
        result = policy(observation, actions=actions, is_pad=is_pad)
        assert isinstance(result, dict)
        values = policy.observation_tensor(observation)
        normalized_observation = normalizer.normalize_observation(values)
        torch.manual_seed(6)
        prediction, _, (mu, logvar) = policy.model(
            normalized_observation, actions=normalized_actions, is_pad=is_pad
        )
        assert mu is not None and logvar is not None
        expected = act_loss(prediction, normalized_actions, is_pad, mu, logvar, kl_weight=config.kl_weight)
    assert float(result["l1"]) == float(expected["l1"])
    assert float(result["loss"]) == float(expected["loss"])


def test_the_answered_chunk_is_denormalised_into_the_environment_units() -> None:
    """Checks that the answered chunk is denormalised into the environment's units.

    The wrapper is handed raw observations and answers raw actions; only the layer inside sees normalised numbers. The
    answer is pinned as exactly ``denormalize_action`` of the last decoder layer's row, so both halves are checked at
    once: the input is normalised, the output is undone, and the row returned is the stack's own answer rather than an
    auxiliary one.
    """
    config = _config()
    policy = _policy(config).eval()
    observation = _observation(config)
    with torch.no_grad():
        answer = policy(observation)
        assert isinstance(answer, torch.Tensor)
        values = policy.observation_tensor(observation)
        prediction, _, _ = policy.model(policy.normalizer.normalize_observation(values))
    expected = policy.normalizer.denormalize_action(prediction[-1])
    assert tuple(answer.shape) == (_BATCH, config.chunk_size, config.action_dim)
    assert not torch.equal(answer, prediction[-1]), "the answer has to be in the environment's units"
    assert torch.equal(answer, expected)


# ---------------------------------------------------------------------------- observation groups


def test_observation_tensor_concatenates_the_declared_groups_in_order() -> None:
    """Checks that the declared groups are concatenated in order, by reading the numbers rather than the width.

    The declared order is what the model's input columns mean, so a swap is a different function with the same shape.
    The two groups hold numbers that cannot be confused, so the assembled vector is read column by column.
    """
    config = _config(observation_dim=7)
    policy = _policy(config, groups=("a", "b"))
    first = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    second = 100.0 + torch.arange(8, dtype=torch.float32).reshape(2, 4)
    tensor = policy.observation_tensor({"a": first, "b": second})
    assert tuple(tensor.shape) == (2, 7)
    assert tensor[:, :3].tolist() == first.tolist()
    assert tensor[:, 3:].tolist() == second.tolist()


def test_observation_tensor_refuses_a_missing_group_by_name() -> None:
    """Refuses a declared group the observation does not carry, naming it and what did arrive."""
    config = _config(observation_dim=7)
    policy = _policy(config, groups=("a", "b"))
    with pytest.raises(ValueError) as error:
        policy.observation_tensor({"a": torch.zeros(2, 3)})
    message = str(error.value)
    assert "missing ['b']" in message, message
    assert "['a']" in message, message


def test_observation_tensor_refuses_a_width_the_model_was_not_built_for() -> None:
    """Refuses a group mapping whose assembled width is not the one the model was built for.

    The declared groups are the model's input columns, so a width that disagrees is a checkpoint that cannot load, and
    the message quotes both widths so the mismatch can be traced to a checkpoint rather than to the data.
    """
    config = _config(observation_dim=7)
    policy = _policy(config, groups=("a", "b"))
    with pytest.raises(ValueError) as error:
        policy.observation_tensor({"a": torch.zeros(2, 3), "b": torch.zeros(2, 5)})
    message = str(error.value)
    assert "built for 7" in message, message
    assert "hold 8" in message, message


# ---------------------------------------------------------------------------- the training loop


def test_fitting_a_chunk_length_the_model_does_not_answer_is_refused_before_the_first_step() -> None:
    """Refuses a training loop asked to cut a chunk length the model does not answer, before it takes any step.

    The model's chunk length is part of its architecture: the query tokens, the position table and the loss's prediction
    all have that many rows, so a loop cutting a different number would train against a target the decoder never
    answers. The refusal names both numbers, and the weights are compared with a copy taken before the call, because
    "refused" has to mean no optimiser step was taken rather than one step and then an exception.
    """
    config = _config(chunk_size=4)
    policy = _policy(config)
    samples = _samples(config, frames=6, chunk_size=4)
    before = copy.deepcopy(policy.state_dict())
    with pytest.raises(ValueError) as error:
        fit(policy, samples, chunk_size=3, epochs=1, device="cpu")
    message = str(error.value)
    assert f"chunks of {config.chunk_size} steps" in message, message
    assert "asked to cut 3" in message, message
    assert "chunk_size=3" in message, message
    after = policy.state_dict()
    assert set(after) == set(before)
    for name, value in before.items():
        assert torch.equal(value, after[name]), name
    assert all(parameter.grad is None for parameter in policy.parameters())
