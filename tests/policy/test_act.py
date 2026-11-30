"""ACT: the model's shapes, its loss arithmetic, its determinism, its normaliser and its vision branch.

**Why this file exists.** ``policy/act.py`` is the first real model in this repository, and most of what can go wrong in
it produces a tensor of a plausible shape holding a plausible number: a chunk cut on the wrong axis, a padding mask that
leaks into the loss, a latent drawn at evaluation time, an observation concatenated in the wrong group order, or a
target compared in the environment's units while the prediction is in normalised ones. None of those raise, and none of
them are visible in a training curve until they are expensive. So the properties below are measured against something
built independently of the code under test wherever that is possible: the KL against its hand-written formula, the
normalised loss against a hand-assembled ``act_loss`` call, the group order against the numbers that went in, and the
padded tail by *bit* equality rather than by closeness.

**The padding claim is asserted with ``==``, not ``isclose``.** ``act_loss`` masks the padded rows and divides by the
number of valid entries, which the module docstring states as a deliberate difference from the published
implementation; the only way to see that masked rows contribute *nothing* - not a rounding, not a small leak - is to
fill them with large values and require the identical float back.

**Inference has to be reproducible, and is**, because ``z`` is the prior's zero mean rather than a draw. The test
measures that the only way it means anything: reseed the generator *differently* between two calls and require
bit-identical answers. The control is the same reseeding around a training call, which must differ - without it the
test would also pass on a build where the seed is ignored everywhere, including where it matters.

**One measured property is deliberate.** The first decoder layer's self-attention receives an exactly zero gradient,
because every query starts at zero and the gradient of an attention weight is the inner product of the loss gradient
with the value it mixes. The module docstring states this as expected; the test below is what stops a later change from
altering the layer and silently changing what is trained.

**The chunk length belongs to the model, not to the call.** A demonstrated chunk longer than ``chunk_size`` is cut to
it - once, at the policy seam, so that the encoder's actions, the loss's target and the padding mask are the same slice
- and a chunk shorter than ``chunk_size`` is refused by name rather than compared against a prediction it cannot match.
A training loop asked for a chunk length the model does not answer is refused before it takes its first step, so the
mismatch cannot be paid for with a half-trained checkpoint.

**This file is the network and the seam a controller drives it through; the rest of the model is beside it.** What
the configuration refuses before a model is built is `test_act_config.py`, the attention split and the vision path
are `test_act_attention.py`, the wrapper's normalised units, its observation groups and the training loop are
`test_act_policy.py`, and the tiny configuration every case is built from is `_act_scene.py`.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from control import Controller  # noqa: E402
from policy.act import ACT, act_loss, kl_divergence  # noqa: E402
from policy.adapter import ModelController  # noqa: E402
from policy.interfaces import ModelPolicy  # noqa: E402

from _act_scene import _BATCH, _chunk, _config, _observation, _policy  # noqa: E402


# ---------------------------------------------------------------------------- shapes


def test_the_forward_shapes_are_one_chunk_per_layer_and_one_latent_per_sample() -> None:
    """Pins what every consumer reads: a chunk per decoder layer, one padding logit each, and the posterior in training.

    At inference the posterior is not computed at all, so ``mu`` and ``logvar`` are ``None`` rather than zeros, which
    is what makes "is this call being trained?" answerable from the return value instead of from the caller's intent.
    The training call then has them at ``(batch, latent_dim)`` with the middle axis absent, not a chunk of one.
    """
    config = _config()
    model = ACT(config)
    observation = _observation(config)
    with torch.no_grad():
        prediction, is_pad_prediction, (mu, logvar) = model(observation["policy"])
        assert tuple(prediction.shape) == (config.decoder_layers, _BATCH, config.chunk_size, config.action_dim)
        assert tuple(is_pad_prediction.shape) == (config.decoder_layers, _BATCH, config.chunk_size, 1)
        assert mu is None and logvar is None
        actions, is_pad = _chunk(config)
        _, _, (trained_mu, trained_logvar) = model(observation["policy"], actions=actions, is_pad=is_pad)
    assert trained_mu is not None and trained_logvar is not None
    assert tuple(trained_mu.shape) == (_BATCH, config.latent_dim)
    assert tuple(trained_logvar.shape) == (_BATCH, config.latent_dim)


def test_a_chunk_longer_than_chunk_size_is_cut_to_it() -> None:
    """Cuts a demonstrated chunk that runs past the model's horizon, which is what ACT's own training loop does.

    The cut is pinned by equality with a call on an already-cut chunk rather than by the output shape alone: a model
    that dropped the extra rows and one that folded them into the memory would both answer the right shape, and the
    second would be a different function.
    """
    config = _config()
    model = ACT(config)
    observation = _observation(config)
    long_actions, long_pad = _chunk(config, length=config.chunk_size + 3)
    assert long_actions.shape[1] > config.chunk_size, "the fixture has to be longer than the horizon"
    with torch.no_grad():
        torch.manual_seed(3)
        long_prediction, _, (mu, logvar) = model(observation["policy"], actions=long_actions, is_pad=long_pad)
        torch.manual_seed(3)
        cut_prediction, _, (cut_mu, _) = model(
            observation["policy"],
            actions=long_actions[:, : config.chunk_size],
            is_pad=long_pad[:, : config.chunk_size],
        )
    assert long_prediction.shape[2] == config.chunk_size
    assert torch.equal(long_prediction, cut_prediction)
    assert mu is not None and cut_mu is not None
    assert torch.equal(mu, cut_mu)


@pytest.mark.parametrize(("batch", "action_dim"), [(2, 5), (3, 3)])
def test_a_chunk_of_the_wrong_action_width_or_batch_is_refused_naming_both_shapes(batch: int, action_dim: int) -> None:
    """Refuses a chunk with a transposed or mislabelled axis, naming both the shape it has and the one expected.

    The two cases are the two axes a caller gets wrong: a chunk with the wrong number of action components, and a chunk
    whose batch belongs to a different observation. The message quotes the expected batch and action width as well as
    the whole shape that arrived.
    """
    config = _config()
    model = ACT(config)
    observation = _observation(config)
    actions = torch.randn(batch, config.chunk_size, action_dim)
    is_pad = torch.zeros(batch, config.chunk_size, dtype=torch.bool)
    with pytest.raises(ValueError) as error:
        model(observation["policy"], actions=actions, is_pad=is_pad)
    message = str(error.value)
    assert f"({_BATCH}, chunk, {config.action_dim})" in message, message
    assert f"got {tuple(actions.shape)}" in message, message


@pytest.mark.parametrize(("with_actions", "with_is_pad"), [(True, False), (False, True)])
def test_a_training_chunk_and_its_padding_mask_are_required_together(with_actions: bool, with_is_pad: bool) -> None:
    """Refuses a training chunk or a padding mask that arrives without the other, both ways round.

    The pair says which rows are supervised, so either one alone is a call whose meaning is not stated. Both directions
    are checked because the two failures are different mistakes: a chunk with no mask would be trained on padding it
    never declared, and a mask with no chunk describes rows that do not exist.
    """
    config = _config()
    model = ACT(config)
    observation = _observation(config)
    actions, is_pad = _chunk(config)
    with pytest.raises(ValueError) as error:
        model(
            observation["policy"],
            actions=actions if with_actions else None,
            is_pad=is_pad if with_is_pad else None,
        )
    assert "padding" in str(error.value), str(error.value)


# ---------------------------------------------------------------------------- the chunk at the policy seam


def test_a_chunk_longer_than_chunk_size_is_cut_to_it_at_the_policy_seam() -> None:
    """Cuts a demonstrated chunk longer than ``chunk_size`` to it, and reports the loss of the cut chunk.

    The cut is made once, before normalising, so the encoder's actions, the loss's target and the padding mask are the
    same slice. The claim is exact equality of all three reported numbers with the same call on an already-cut chunk
    under the same seed: a wrapper that normalised the whole chunk and cut only the loss's copy would answer numbers
    that merely look close, and the difference would be a target the model never saw.
    """
    config = _config()
    policy = _policy(config)
    observation = _observation(config)
    long_actions, long_pad = _chunk(config, length=config.chunk_size + 3)
    cut = config.chunk_size
    assert long_actions.shape[1] > cut, "the fixture has to be longer than the horizon"
    with torch.no_grad():
        torch.manual_seed(11)
        long_result = policy(observation, actions=long_actions, is_pad=long_pad)
        torch.manual_seed(11)
        cut_result = policy(observation, actions=long_actions[:, :cut], is_pad=long_pad[:, :cut])
    assert isinstance(long_result, dict) and isinstance(cut_result, dict)
    assert set(long_result) == {"loss", "l1", "kl"}
    assert float(long_result["l1"]) > 0.0
    for key in ("loss", "l1", "kl"):
        assert float(long_result[key]) == float(cut_result[key]), key


def test_a_chunk_shorter_than_chunk_size_is_refused_naming_both_lengths() -> None:
    """Refuses a demonstrated chunk shorter than ``chunk_size``, and says how a short chunk is meant to be padded.

    A short chunk is the shape the loss cannot use at all: the prediction is one row per query token, so a target with
    fewer rows has nothing to be compared against. The refusal names both lengths and points at the padding a chunk that
    ran past the end of its episode is supposed to carry, because that padding is what makes a chunk long enough.
    """
    config = _config()
    policy = _policy(config)
    observation = _observation(config)
    short = config.chunk_size - 2
    actions, is_pad = _chunk(config, length=short)
    policy.zero_grad(set_to_none=True)
    with pytest.raises(ValueError) as error:
        policy(observation, actions=actions, is_pad=is_pad)
    message = str(error.value)
    assert f"model's {config.chunk_size} steps" in message, message
    assert f"holds {short}" in message, message
    assert "pads a chunk that runs past the end of its episode with the episode's last action" in message, message
    assert "is_pad" in message, message
    assert all(parameter.grad is None for parameter in policy.parameters())


# ---------------------------------------------------------------------------- the loss


def test_the_l1_is_a_function_of_the_valid_rows_only_exactly() -> None:
    """Ignores the padded tail exactly, and answers exactly zero when every row of the chunk is padding.

    The loss normalises by the valid entries, so padding must not move it by one rounding. The padded targets are
    replaced with large random values, which is the strongest form of the claim available: an implementation that
    masked and then divided by every entry, or that summed the masked rows anyway, would move the number. Bit equality
    is required because "close" is exactly what a leak of a few padded rows looks like. The fully-padded batch is the
    same property at its boundary, where the valid count is zero and the division would be a ``nan`` without the clamp.
    """
    config = _config()
    model = ACT(config)
    observation = _observation(config)
    actions, is_pad = _chunk(config, pad_from=config.chunk_size - 2)
    with torch.no_grad():
        prediction, _, (mu, logvar) = model(observation["policy"], actions=actions, is_pad=is_pad)
        assert mu is not None and logvar is not None
        honest = act_loss(prediction, actions, is_pad, mu, logvar, kl_weight=0.0)
        torch.manual_seed(17)
        spoiled_actions = torch.where(is_pad.unsqueeze(-1), 100.0 * torch.randn_like(actions), actions)
        spoiled = act_loss(prediction, spoiled_actions, is_pad, mu, logvar, kl_weight=0.0)
        nothing_valid = act_loss(prediction, spoiled_actions, torch.ones_like(is_pad), mu, logvar, kl_weight=0.0)
    assert not torch.equal(spoiled_actions, actions), "the padded rows have to actually change"
    assert float(honest["l1"]) > 0.0
    assert float(spoiled["l1"]) == float(honest["l1"])
    assert float(nothing_valid["l1"]) == 0.0


def test_the_reported_loss_is_the_l1_plus_the_weighted_kl() -> None:
    """Reports the two halves unweighted, and the loss as exactly their weighted sum.

    ``l1`` and ``kl`` are what a curve is read through, so a dict that reported the weighted terms, or a loss that
    re-derived one of them, would make every training curve unreadable; the exact identity is asserted rather than the
    presence of three floats.
    """
    config = _config(kl_weight=3.0)
    model = ACT(config)
    observation = _observation(config)
    actions, is_pad = _chunk(config, pad_from=1)
    with torch.no_grad():
        prediction, _, (mu, logvar) = model(observation["policy"], actions=actions, is_pad=is_pad)
        assert mu is not None and logvar is not None
        result = act_loss(prediction, actions, is_pad, mu, logvar, kl_weight=config.kl_weight)
    assert set(result) == {"loss", "l1", "kl"}
    assert float(result["kl"]) > 0.0
    assert float(result["loss"]) == float(result["l1"] + config.kl_weight * result["kl"])


def test_the_kl_of_the_standard_normal_against_itself_is_exactly_zero() -> None:
    """Checks that the KL of the standard normal against itself is exactly zero, not merely small.

    ``mu = 0, logvar = 0`` is the prior inference samples from, and a KL off by a constant is invisible in a training
    curve while shifting every number in it.
    """
    assert float(kl_divergence(torch.zeros(4, 3), torch.zeros(4, 3))) == 0.0


def test_the_kl_is_the_hand_computed_diagonal_gaussian_divergence() -> None:
    """Checks the KL against the formula written out by hand, so the two cannot share an error.

    The sum is over the latent and the mean over the batch, which is what makes the KL comparable between a batch of
    five and a batch of sixty-four.
    """
    torch.manual_seed(5)
    mu = torch.randn(5, 4)
    logvar = torch.randn(5, 4)
    expected = 0.5 * (logvar.exp() + mu.pow(2) - 1.0 - logvar).sum(dim=-1).mean()
    assert float(expected) > 0.0
    assert float(kl_divergence(mu, logvar)) == pytest.approx(float(expected), rel=1e-6)


# ---------------------------------------------------------------------------- determinism


def test_inference_is_deterministic_and_draws_no_latent_sample() -> None:
    """Measures that inference draws no latent sample, by reseeding the generator between two calls.

    ``z`` is zero at inference, so the answer is a function of the observation alone. The generator is reseeded
    differently between the two calls: were a latent sample drawn anywhere, the answers would differ. The control
    reseeds the same way around a *training* call, which must differ - without it the test would also pass on a build
    where the seed is ignored everywhere, including where it matters.
    """
    config = _config()
    model = ACT(config).eval()
    policy = _policy(config).eval()
    observation = _observation(config)
    actions, is_pad = _chunk(config)
    with torch.no_grad():
        torch.manual_seed(0)
        first, _, _ = model(observation["policy"])
        torch.manual_seed(987654321)
        second, _, _ = model(observation["policy"])
        assert torch.equal(first, second)
        torch.manual_seed(0)
        one = policy.act(observation)
        torch.manual_seed(987654321)
        two = policy.act(observation)
        assert torch.equal(one, two)
    torch.manual_seed(0)
    trained_one, _, _ = model(observation["policy"], actions=actions, is_pad=is_pad)
    torch.manual_seed(987654321)
    trained_two, _, _ = model(observation["policy"], actions=actions, is_pad=is_pad)
    assert not torch.equal(trained_one, trained_two), "the control: the seed has to matter when a latent is drawn"


# ---------------------------------------------------------------------------- the policy seam


class _FakeActionManager:
    """The one attribute the adapter reads off the action manager."""

    total_action_dim = 3


class _FakeObservationManager:
    """Serves the named group as a constant batch on the environment's device."""

    def __init__(self, dims: dict[str, int], num_envs: int) -> None:
        self.dims = dict(dims)
        self.num_envs = int(num_envs)
        self.group_obs_dim = {name: (dim,) for name, dim in self.dims.items()}

    def compute_group(self, name: str) -> torch.Tensor:
        """Returns one ``(num_envs, dim)`` block of constant values."""
        return torch.full((self.num_envs, self.dims[name]), 0.25)


class _FakeEnv:
    """The surface a model controller is allowed to touch."""

    def __init__(self, dims: dict[str, int], num_envs: int = _BATCH) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device("cpu")
        self.action_manager = _FakeActionManager()
        self.observation_manager = _FakeObservationManager(dims, num_envs)


def test_an_act_policy_is_a_model_policy_a_controller_can_drive() -> None:
    """Checks the two structural contracts and then lets a controller drive the policy.

    Both contracts are structural, so the conformance is asserted and then used rather than assumed. The controller is
    the only consumer that matters: it asks the model for a chunk and emits one row per control step, so the shape it
    returns - ``(num_envs, action_dim)`` on the environment's device - is the whole contract between the two, and the
    chunk length it records is the model's horizon.
    """
    config = _config(observation_dim=5, chunk_size=4)
    policy = _policy(config).eval()
    assert isinstance(policy, ModelPolicy)
    controller = ModelController(policy)
    assert isinstance(controller, Controller)
    env = _FakeEnv({"policy": config.observation_dim})
    action = controller.act(env)
    assert tuple(action.shape) == (env.num_envs, env.action_manager.total_action_dim)
    assert controller.chunk_size == config.chunk_size


def test_reset_exists_and_does_nothing() -> None:
    """Checks that ``reset`` exists, accepts both forms of the argument, and changes nothing.

    ACT keeps no per-environment state, so a reset must not change the next answer. It is still part of the protocol -
    the runtime calls it on every episode boundary - so it has to accept both a named slice of the batch and the whole
    of it.
    """
    config = _config()
    policy = _policy(config).eval()
    observation = _observation(config)
    before = policy.act(observation)
    assert policy.reset() is None
    assert policy.reset(torch.tensor([0])) is None
    after = policy.act(observation)
    assert torch.equal(before, after)


def test_the_first_decoder_layers_self_attention_receives_no_gradient() -> None:
    """Checks that the first decoder layer's self-attention receives exactly no gradient, with the second as control.

    The module docstring states this as expected and explains it - every query starts at zero, so layer 0's
    self-attention mixes only zeros, and the gradient of an attention weight is the inner product of the loss gradient
    with the value it mixes. The second decoder layer reads a non-zero input, so it is the control: a zero there would
    mean the loss had stopped reaching the decoder at all, which is a different fact from the zero measured on the
    first layer.
    """
    config = _config(decoder_layers=2)
    policy = _policy(config).train()
    observation = _observation(config, batch=3, seed=8)
    actions, is_pad = _chunk(config, batch=3, seed=9, pad_from=1)
    result = policy(observation, actions=actions, is_pad=is_pad)
    assert isinstance(result, dict)
    policy.zero_grad(set_to_none=True)
    result["loss"].backward()
    first = policy.model.transformer.decoder.layers[0].self_attn.in_proj_weight.grad
    second = policy.model.transformer.decoder.layers[1].self_attn.in_proj_weight.grad
    assert first is not None and second is not None
    assert float(first.norm()) == 0.0
    assert float(second.norm()) > 0.0
