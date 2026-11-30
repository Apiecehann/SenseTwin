"""Diffusion Policy: the schedule, the sampler, the loss, and that it answers a chunk a run can use.

**Why this file exists.** ACT's tests can lean on a network whose output *is* the answer; here the answer is produced by
a ladder of network calls, and every way that ladder can be wrong produces actions of exactly the right shape. A
schedule that does not reach pure noise trains on noise the model can see through; a DDIM step with an algebra error
returns something that drifts with the number of steps; an unclipped chunk estimate divided by
``sqrt(alphas_cumprod)`` — a thousandth at the top of a 100-step schedule — is the noise the call started from. So the
tests below are arithmetic wherever they can be: the corruption is inverted exactly by the estimate it induces, the
ladder is driven with a noise predictor that *knows* the demonstrated chunk and has to return it, the masked loss is
compared against the same loss with the padded rows replaced, and the count of network calls per answered chunk is
counted rather than asserted from the configuration.

**The one number that is a measurement** is the training loss of the tiny model on the deterministic-mapping fixture
(:func:`test_a_tiny_diffusion_model_learns_to_predict_the_noise`): the MSE of the first epoch against the last, because
"it learns" is not a property a shape can show.

The model's own construction — every field a configuration refuses and the camera path through the encoder tier
— is `test_diffusion_model.py`'s; the registry, the checkpoint and the controller are
`test_diffusion_runtime.py`'s; and the helpers all three state the same way are in `_diffusion_scene.py`.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from policy import (  # noqa: E402
    DENOISERS,
    DenoiserCfg,
    DiffusionConfig,
    DiffusionPolicy,
    Normalizer,
    evaluate,
    fit,
)
from policy.diffusion import DIFFUSION_SCHEDULES, DiffusionNet, GaussianDiffusion, diffusion_betas  # noqa: E402
from policy.encoders import CAMERA_GROUP, ENCODERS, EncoderCfg  # noqa: E402

from _diffusion_scene import _Pooled, _config, _normalizer, _policy  # noqa: E402


# ---------------------------------------------------------------------------- the schedule


def test_both_schedules_are_monotone_and_capped() -> None:
    """A beta is a growing variance, and the cumulative signal strength only falls.

    Two published schedules: the linear ramp and the cosine one. Both have to be monotone in the noise they add, or the
    ladder's steps are not ordered, and neither may exceed the cap — a step that removes a whole chunk is not a step.
    """
    for schedule in DIFFUSION_SCHEDULES:
        betas = diffusion_betas(steps=100, schedule=schedule, beta_start=1e-4, beta_end=2e-2)
        assert betas.shape == (100,)
        assert float(betas.min()) > 0.0 and float(betas.max()) <= 0.999 + 1e-6
        cumulative = torch.cumprod(1.0 - betas, dim=0)
        assert bool((cumulative[1:] < cumulative[:-1]).all()), f"{schedule} does not lose signal monotonically"
        assert float(cumulative[0]) > 0.99


def test_the_cosine_schedule_reaches_pure_noise_where_the_linear_ramp_over_100_steps_does_not() -> None:
    """The reason the released configurations moved to the cosine schedule, measured rather than quoted.

    One hundred steps is the published training budget. A linear ramp of ``1e-4`` to ``2e-2`` over a hundred steps
    leaves **0.3636** of the signal at the last step, so the noisiest training sample still shows the model a third of
    its target; the cosine schedule's last step reaches **0.0** (capped at ``0.999`` beta, so ``alphabar`` is about
    ``4e-5``). Both are published configurations, and the difference is why the second one is this model's default.
    """
    linear = torch.cumprod(1.0 - diffusion_betas(steps=100, schedule="linear", beta_start=1e-4, beta_end=2e-2), dim=0)
    cosine = torch.cumprod(
        1.0 - diffusion_betas(steps=100, schedule="squaredcos", beta_start=1e-4, beta_end=2e-2), dim=0
    )
    assert float(linear[-1]) == pytest.approx(0.3636, abs=1e-3)
    assert float(cosine[-1]) < 1e-4, "the cosine schedule's last step is pure noise"


def test_an_unknown_schedule_is_refused_by_name() -> None:
    """A schedule nobody implements is a refusal, not a fall back to the one that exists."""
    with pytest.raises(ValueError, match="noise schedule"):
        diffusion_betas(steps=10, schedule="cosine-ish", beta_start=1e-4, beta_end=2e-2)
    with pytest.raises(ValueError, match="noise schedule"):
        _config(beta_schedule="linear-ish")


def test_the_sampler_walks_the_schedule_and_never_invents_a_step() -> None:
    """The ladder is a subset of the training grid, in descending order, with the last step at each end.

    A ladder shorter than the schedule is a coarser walk over the same schedule — the published configuration's
    ``num_inference_steps`` against ``num_train_timesteps`` — so its rungs have to be steps the model was trained on.
    """
    diffusion = GaussianDiffusion(_config(diffusion_steps=100, inference_steps=8))
    ladder = diffusion.timesteps()
    assert ladder[0] == 99 and ladder[-1] == 0
    assert list(ladder) == sorted(ladder, reverse=True)
    assert len(ladder) == len(set(ladder)) == 8
    assert all(0 <= step < 100 for step in ladder)
    with pytest.raises(ValueError, match="more rungs than the schedule has steps"):
        _config(diffusion_steps=8, inference_steps=100)


# ---------------------------------------------------------------------------- the arithmetic


def test_the_estimate_inverts_the_corruption_it_was_trained_on() -> None:
    """Given the noise that was mixed in, the estimate of the chunk is the chunk — exactly.

    This is what makes the training objective the right one: if the network answers the noise it was shown, DDIM's first
    step recovers the demonstrated chunk with no residual, so the ladder has nothing left to undo. Measured over the
    whole grid of a small schedule, in float32: the largest deviation is **1.76e-5**, which is float32's own resolution
    at these magnitudes rather than a residual of the algebra.
    """
    policy = _policy()
    actions = torch.randn(2, 3, 8)
    noise = torch.randn(2, 3, 8)
    worst = 0.0
    for step in range(policy.diffusion.steps):
        timestep = torch.full((2,), step, dtype=torch.long)
        corrupted = policy.diffusion.corrupt(actions, noise, timestep)
        estimated = policy.diffusion.predicted_actions(corrupted, noise, timestep)
        worst = max(worst, float((estimated - actions).abs().max()))
    assert worst < 1e-4, f"the estimate inverted the corruption to within {worst}"


def test_the_loss_is_the_noise_s_error_over_the_valid_rows_only() -> None:
    """Padding cannot change the objective, so what a padded tail contains is not a training signal.

    The same argument as ACT's L1: a chunk that runs past the end of its episode is padded with the episode's last
    action, and a loss that divided by every entry would both depend on how much padding a batch held and give the
    frames nearest an episode's end the weakest gradient. Here the padded entries of the *prediction* are replaced with
    numbers of a different scale and the objective is checked to be bit-identical.
    """
    policy = _policy()
    predicted = torch.randn(2, 3, 8)
    noise = torch.randn(2, 3, 8)
    is_pad = torch.zeros(2, 8, dtype=torch.bool)
    is_pad[:, 5:] = True
    original = policy.diffusion.squared_error(predicted, noise, is_pad)
    spoiled = predicted.clone()
    spoiled[:, :, 5:] = 1000.0
    same = policy.diffusion.squared_error(spoiled, noise, is_pad)
    assert torch.equal(original["loss"], same["loss"]), "the padded rows reached the objective"
    assert original["loss"] is original["mse"], "the objective is the reported term, the same tensor"

    unpadded = policy.diffusion.squared_error(predicted, noise, torch.zeros(2, 8, dtype=torch.bool))
    assert not torch.equal(original["loss"], unpadded["loss"]), "the control: the mask has to matter somewhere"


def test_the_bound_is_what_keeps_the_estimate_where_the_demonstrations_were() -> None:
    """An unbounded chunk estimate at the noisiest rung is not a chunk.

    DDIM's estimate divides by ``sqrt(alphas_cumprod)``, which is ``4e-5`` at the top of this schedule, so a noise
    prediction that is wrong by an ordinary amount becomes an estimate **more than a hundred times** the size of any
    demonstrated action — the factor this test asserts. The published implementation clips the estimate into the range
    its normalisation maps the data onto; here that range is the normaliser's own, and the assertion is the difference:
    bounded, the estimate is inside the demonstrated span, unbounded it is far outside it.
    """
    policy = _policy()
    actions = torch.full((2, 3, 8), 0.5)
    noise = torch.randn(2, 3, 8)
    top = max(policy.diffusion.timesteps())
    timestep = torch.full((2,), top, dtype=torch.long)
    corrupted = policy.diffusion.corrupt(actions, noise, timestep)
    wrong = torch.full_like(noise, 0.5)
    low, high = policy.normalizer.action_range
    bounds = (low.reshape(1, -1, 1), high.reshape(1, -1, 1))

    unbounded = policy.diffusion.predicted_actions(corrupted, wrong, timestep)
    bounded = policy.diffusion.predicted_actions(corrupted, wrong, timestep, bounds)
    assert float(unbounded.abs().max()) > 100.0, "the control: without a bound the estimate leaves the data's span"
    assert float(bounded.min()) >= float(low.min()) and float(bounded.max()) <= float(high.max())


def test_the_sampled_chunk_is_inside_the_demonstrated_range_without_any_training() -> None:
    """An untrained model's sample is bounded, which is what makes the ladder's output an action-shaped number.

    Not a claim about quality: a random network's answer is a random answer, and the assertion is that it is a random
    answer *inside the range the demonstrations covered* rather than a number scaled by a thousandth.
    """
    policy = _policy()
    low, high = policy.normalizer.action_range
    answer = policy.act({"policy": torch.randn(4, 5)})
    assert tuple(answer.shape) == (4, 8, 3)
    normalized = policy.normalizer.normalize_action(answer)
    assert float(normalized.min()) >= float(low.min()) - 1e-4
    assert float(normalized.max()) <= float(high.max()) + 1e-4


def test_a_normaliser_that_states_no_range_is_refused_by_name() -> None:
    """Statistics with a mean and a deviation say nothing about how large an answer can be."""
    plain = Normalizer(torch.zeros(5), torch.ones(5), torch.zeros(3), torch.ones(3))
    assert plain.action_range is None
    policy = _policy(normalizer=plain)
    with pytest.raises(ValueError, match="states no range"):
        policy.act({"policy": torch.randn(2, 5)})


def test_the_ladder_returns_the_demonstrated_chunk_when_the_noise_is_predicted_exactly() -> None:
    """Drives the whole sampling path with a denoiser that knows the answer, and reads the answer back.

    The noise predictor is replaced by one that inverts the corruption exactly for a chosen chunk, which is the one
    implementation a diffusion sampler can be checked against without training: whatever the ladder does to the noise it
    started from, it has to end at the chunk the oracle was built for — through the seeded draw, the eight rungs, the
    DDIM algebra, the bound and the transpose between the network's layout and an action chunk's.
    """
    policy = _policy()
    # The chunk a run reads is (batch, chunk, action_dim) and the network's is (batch, action_dim, chunk): the
    # normaliser works in the first layout, the ladder in the second, which is one transpose on either side.
    target = policy.normalizer.normalize_action(torch.full((2, 8, 3), 0.4)).transpose(1, 2)

    def oracle(
        sample: torch.Tensor,
        timestep: torch.Tensor,
        observation: torch.Tensor,
        sensed: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Returns the noise that would have produced ``target`` from ``sample``."""
        strength = policy.diffusion.alphas_cumprod[timestep].reshape(-1, 1, 1)
        return (sample - strength.sqrt() * target) / (1.0 - strength).sqrt()

    policy.model.forward = oracle  # type: ignore[method-assign]
    answer = policy.act({"policy": torch.randn(2, 5)})
    assert torch.allclose(policy.normalizer.normalize_action(answer), target.transpose(1, 2), atol=1e-4)


# ---------------------------------------------------------------------------- the model, as a policy


def test_a_call_is_a_function_of_its_observation_and_costs_the_ladder() -> None:
    """Two calls agree, a different seed does not, and one answered chunk is one network call per rung.

    The published inference draws its starting noise from the ambient generator, so two evaluations agree only if the
    number of calls before each agrees. This model draws from a generator it seeds from its own configuration, which is
    what makes the chunk a function of the observation — and it costs the ladder, which is the number a budget is
    compared at.
    """
    policy = _policy()
    observation = {"policy": torch.randn(2, 5)}
    first = policy.act(observation)
    second = policy.act(observation)
    assert torch.equal(first, second), "a call is a function of its observation"

    other = _policy(replace(policy.config, sample_seed=7))
    other.load_state_dict(policy.state_dict())
    assert not torch.equal(first, other.act(observation)), "the seed is what the noise draw is a function of"

    calls = {"count": 0}

    def counted(module, args, output):
        """Counts one denoiser call."""
        calls["count"] += 1

    handle = policy.model.register_forward_hook(counted)
    policy.act(observation)
    handle.remove()
    assert calls["count"] == policy.inference_steps == 8


def test_a_demonstrated_chunk_of_the_wrong_length_is_refused_by_name() -> None:
    """The horizon is the architecture's, and the target's length is the loop's: the two are one number."""
    policy = _policy()
    with pytest.raises(ValueError, match="exactly the model's 8 steps"):
        policy(
            {"policy": torch.randn(2, 5)},
            actions=torch.randn(2, 4, 3),
            is_pad=torch.zeros(2, 4, dtype=torch.bool),
        )


def test_a_training_chunk_needs_its_padding_mask() -> None:
    """A training chunk without ``is_pad`` is a chunk whose padded rows nobody said not to fit."""
    policy = _policy()
    with pytest.raises(ValueError, match="needs the chunk it describes"):
        policy({"policy": torch.randn(2, 5)}, is_pad=torch.zeros(2, 8, dtype=torch.bool))


def test_a_film_block_conditions_on_the_vector_it_is_handed() -> None:
    """The condition is a per-channel scale and shift the block predicts, which is how one denoiser serves a batch.

    Two different conditions on the same input have to give two different outputs, or the network would be answering
    the same chunk for every observation in a batch.
    """
    net = DiffusionNet(_config())
    sample = torch.randn(2, 3, 8)
    observation = torch.randn(2, 5)
    timestep = torch.full((2,), 3, dtype=torch.long)
    one = net(sample, timestep, observation)
    two = net(sample, timestep, observation + 1.0)
    assert tuple(one.shape) == (2, 3, 8)
    assert not torch.allclose(one, two), "the observation reached no block"


def test_the_condition_is_the_step_and_the_observation_at_the_width_it_was_built_for() -> None:
    """The condition's width is a property of the configuration, so a block can declare its FiLM layer at build time."""
    config = _config()
    net = DiffusionNet(config)
    assert config.condition_dim() == (
        2 * config.embed_dim + len(config.sensors.effective_encoders()) * config.denoiser.width
    )
    condition = net.condition(torch.zeros(2, dtype=torch.long), torch.randn(2, config.observation_dim))
    assert tuple(condition.shape) == (2, config.condition_dim())
    with pytest.raises(ValueError, match="does not read"):
        net.condition(
            torch.zeros(2, dtype=torch.long),
            torch.randn(2, config.observation_dim),
            {CAMERA_GROUP: torch.zeros(2, 1, 2, 2, 3)},
        )


def test_both_denoisers_answer_the_same_chunk_and_read_their_condition() -> None:
    """The two blocks swapped under one model: the same sample, the same condition, a different mixing.

    The whole claim of the tier, as two assertions. The condition is built by the *model* — the step's embedding, the
    observation's and one vector per sensed input — so it is the same object whichever block is named, and each block has
    to answer a different noise for a different condition, or it would be ignoring what the model handed it. And the two
    answers differ, which is the control that they are not one network under two names.
    """
    sample = torch.randn(2, 3, 8)
    answers: dict[str, torch.Tensor] = {}
    for name in sorted(DENOISERS):
        config = _config(denoiser=DenoiserCfg(name=name, width=16, depth=2, heads=4))
        net = DiffusionNet(config)
        assert net.denoiser.width == 16 and net.denoiser.depth == 2
        condition = net.condition(torch.zeros(2, dtype=torch.long), torch.randn(2, config.observation_dim))
        answers[name] = net.denoiser(sample, condition)
        assert tuple(answers[name].shape) == tuple(sample.shape)
        assert not torch.allclose(answers[name], net.denoiser(sample, condition + 1.0)), f"{name} ignored its condition"
    assert not torch.allclose(answers["unet"], answers["vit"]), "two names for one network is not a variation"


# ---------------------------------------------------------------------------- it learns


def test_a_tiny_diffusion_model_learns_to_predict_the_noise() -> None:
    """Trains a tiny model on the deterministic-mapping fixture and reports the first and last epoch's MSE.

    The fixture is ``policy.train``'s: one constant target per episode, repeated along the chunk, with two noise
    channels beside it, so a model that reads the observation can predict the noise exactly and the only alternative is
    to predict nothing and score 1.0. Measured on this fixture, in the normalised units the loss is reported in: the
    first epoch's MSE is **0.986** and the last of sixty is **0.381**, which is **2.6 times** lower and below the 1.0 a
    model that answered the noise's mean would score; the held-out offline error of that model is **0.51** in the
    actions' own units, against an untrained model's **0.69**. Sixty epochs is a budget a CPU test can pay; the fall is
    the objective being learned, and a model that learned nothing would sit at 1.0.
    """
    from tests.policy.test_train import _BATCH, _CHUNK, _samples

    samples = _samples()
    train, validation = samples.split(validation_fraction=0.25, seed=2)
    config = _config(
        observation_dim=samples.observation_dim,
        action_dim=samples.action_dim,
        chunk_size=samples.chunk_size,
        denoiser=DenoiserCfg(width=32, depth=2),
        embed_dim=16,
        diffusion_steps=8,
        inference_steps=8,
    )
    torch.manual_seed(0)
    policy = DiffusionPolicy(
        config,
        train.normalizer(),
        groups=("policy",),
        observation_names=samples.observation_names,
        action_names=samples.action_names,
    )
    report = fit(
        policy, train, validation, epochs=60, batch_size=_BATCH, device="cpu", seed=0, learning_rate=1e-2
    )
    first = report.epochs[0].train_terms["mse"]
    final = report.last.train_terms["mse"]
    assert set(report.last.train_terms) == {"mse"}, "a diffusion policy's objective is the noise's error alone"
    assert final < 0.5 * first, f"first epoch {first:.3f}, last epoch {final:.3f}"
    assert final < 1.0, "predicting the noise's mean scores 1.0, so a model at 1.0 learned nothing"
    offline = evaluate(policy, validation, chunk_size=_CHUNK, batch_size=_BATCH, device="cpu")
    assert offline["overall"] > 0.0 and offline["frames"] == validation.num_frames
    assert offline["overall"] < 1.0, "a model that predicts the mean scores the mean's own error, about 0.69 here"


def test_the_parameter_count_is_what_the_configuration_states() -> None:
    """The published widths, at this task's own observation and action widths, are 36.15 M parameters.

    A state-only model, so the count is the denoiser's alone: the task's 27 observation channels, 8 action channels and
    a 16-step chunk, at the published three levels of 256. The two smaller counts are the sizes the tests and a CPU run
    use, and the whole point of stating the biggest is that it is the number a budget is compared against — 36.15 M
    parameters answering one chunk with a hundred forward passes, against the state-only ACT's 0.175 M answering one
    chunk with one (`docs/09-policy` §7a). Measured for **both** denoisers at the same widths and depths, which is what
    the two numbers say about the pair: at 256 the U-Net is **36,150,152** against the transformer's **2,826,120**,
    because a U-Net doubles its width at every level while a transformer's blocks keep theirs.
    """
    counts = {}
    for name in sorted(DENOISERS):
        for width in (32, 64, 256):
            config = DiffusionConfig(
                observation_dim=27,
                action_dim=8,
                chunk_size=16,
                denoiser=DenoiserCfg(name=name, width=width),
            )
            torch.manual_seed(0)
            policy = DiffusionPolicy(config, _normalizer(27, 8), groups=("policy",))
            counts[(name, width)] = sum(parameter.numel() for parameter in policy.parameters())
    assert counts[("unet", 32)] == 1_052_936
    assert counts[("unet", 64)] == 3_056_264
    assert counts[("unet", 256)] == 36_150_152, "the published configuration at this task's widths"
    assert counts[("vit", 32)] == 141_704
    assert counts[("vit", 64)] == 304_008
    assert counts[("vit", 256)] == 2_826_120


def test_the_per_pixel_attribution_works_on_a_diffusion_model(monkeypatch) -> None:
    """``policy.attribution`` needs no cooperation from a model: it differentiates the answer through whatever it does.

    A sampler's answer is not one forward pass, and the frames reach the network through an encoder, so "the pixels that
    mattered" is a question an implementation could quietly fail to answer — a zero weight, or an error on a tensor that
    is not the model's own input. The weights are the pixels' own gradient either way, which is why this is a test of
    this module and not of that one.
    """
    from policy.attribution import pixel_weight
    from policy.encoders import SensorsCfg

    monkeypatch.setitem(ENCODERS, "probe", _Pooled)
    config = _config(
        sensors=SensorsCfg(cameras=("wrist",), encoders=(EncoderCfg(source="wrist", name="probe", model="test"),))
    )
    torch.manual_seed(0)
    policy = DiffusionPolicy(config, _normalizer(), groups=("policy",))
    observation = {"policy": torch.randn(2, 5)}
    frames = torch.rand(2, 1, 8, 10, 3)
    weight = pixel_weight(policy, observation, frames, method="gradient")
    assert tuple(weight.shape) == (2, 1, 8, 10)
    assert bool(torch.isfinite(weight).all())
    assert bool((weight > 0).any()), "a zero weight everywhere would be an answer nothing depended on"
