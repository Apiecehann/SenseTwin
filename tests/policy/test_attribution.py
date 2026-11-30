"""Per-pixel attribution: the arithmetic of five ways of asking what a pixel did.

**Why this file exists.** ``policy/attribution.py`` is a module whose every output is a tensor of plausible shape full of
plausible numbers — a wrong sign, a gradient taken with respect to a copy nobody reads, a path integral summed with the
left-endpoint rule, an occluded block written into the wrong environment's frame, or an attention map laid on the wrong
grid all produce a picture that looks like an explanation. So the methods are measured against a model whose answer is
**written down**: a stand-in policy whose answer is a fixed linear read of its frames, for which every method's weight is
hand-computable. A gradient is the coefficient, ``pixel * gradient`` is the coefficient times the pixel, the integrated
gradient of a linear model is exact at any number of steps and sums to the answer's change from the baseline, and an
occlusion drop is the sum of the pixels the block hid. The real ACT is exercised separately, for the shape of the weight,
the grid the attention map lands on, and the one property only it can have: a weight for each of its cameras.

**The stand-in is not a mock.** It is a real ``nn.Module`` that is called the way the runtime calls a policy — an
observation mapping and ``sensed={"camera": frames}`` — so what is under test is this module's own path through autograd,
and not a substitute for it.

**This file is the arithmetic of the gradient family and the real ACT; the other method families are split by
subject across the files beside it.** The occlusion method's own arithmetic, block by block and environment by
environment, is `test_attribution_occlusion.py`'s; the decoder's attention map and the cell it lands on is
`test_attribution_attention.py`'s; and the stand-in all three are measured against, with the frames it is handed,
is `_attribution_scene.py`.
"""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from policy.act import ACTConfig, ACTPolicy  # noqa: E402
from policy.attribution import (  # noqa: E402
    BASELINES,
    CHANNEL_REDUCTIONS,
    METHODS,
    METHOD_GRADIENT,
    METHOD_GRADIENT_INPUT,
    METHOD_INTEGRATED_GRADIENTS,
    METHOD_OCCLUSION,
    Target,
    answer_score,
    pixel_weight,
)
from policy.encoders import CAMERA_GROUP  # noqa: E402
from policy.normalize import Normalizer  # noqa: E402
from _attribution_scene import _HEIGHT, _WIDTH, _Linear, _frames, _frames_of, _weights


# ------------------------------------------------------------------ the gradient family


def test_the_gradient_of_a_linear_answer_is_the_weight_itself() -> None:
    """``d s / d pixel`` is the coefficient, for the one model where it can be written down in advance."""
    policy = _Linear(_weights())
    weight = pixel_weight(policy, {"policy": torch.zeros(1, 4)}, _frames(), method=METHOD_GRADIENT)
    expected = _weights().amax(dim=-1)
    assert tuple(weight.shape) == (1, 1, _HEIGHT, _WIDTH)
    assert torch.allclose(weight[0, 0], expected[0], atol=1e-6)


def test_gradient_input_weights_the_gradient_by_the_pixel() -> None:
    """The second method is the first one multiplied by the input, which is why a black pixel has no weight in it."""
    policy = _Linear(_weights())
    frames = _frames()
    weight = pixel_weight(policy, {"policy": torch.zeros(1, 4)}, frames, method=METHOD_GRADIENT_INPUT)
    expected = (_weights() * frames).amax(dim=-1)
    assert torch.allclose(weight[0, 0], expected[0], atol=1e-6)


def test_integrated_gradients_is_exact_for_a_linear_model_at_any_number_of_steps() -> None:
    """A linear model's gradient is one value along the whole path, so the midpoint sum is exact however coarse."""
    policy = _Linear(_weights())
    frames = _frames()
    for steps in (1, 3, 16):
        weight = pixel_weight(
            policy,
            {"policy": torch.zeros(1, 4)},
            frames,
            method=METHOD_INTEGRATED_GRADIENTS,
            baseline="grey",
            ig_steps=steps,
        )
        expected = _weights() * (frames - 0.5)
        assert torch.allclose(weight[0, 0], expected.abs().amax(dim=-1), atol=1e-5), steps


def test_the_integrated_gradient_is_complete_from_the_baseline() -> None:
    """The weights of a one-sided answer sum to the answer's change from the baseline: the plain gradient's gap.

    Measured on a one-channel frame, where the weight *is* the raw integrated gradient — the reduction across channels
    and the sign are the two things that would hide this arithmetic, so a completeness claim is only checkable on a frame
    whose every pixel is on the same side of the baseline. The identity with both signs present is the test below.
    """
    policy = _Linear(_weights(height=6, width=6)[..., :1])
    above = 0.5 + 0.5 * _frames(height=6, width=6)[..., :1]
    for baseline, reference in (("black", 0.0), ("grey", 0.5)):
        weight = pixel_weight(
            policy,
            {"policy": torch.zeros(1, 4)},
            above,
            method=METHOD_INTEGRATED_GRADIENTS,
            baseline=baseline,
            ig_steps=8,
        )
        with torch.no_grad():
            change = float(policy({}, sensed={CAMERA_GROUP: above})) - float(
                policy({}, sensed={CAMERA_GROUP: torch.full_like(above, reference)})
            )
        assert float(weight.sum()) == pytest.approx(change, abs=1e-4)


def test_the_two_signs_of_an_integrated_gradient_add_up_to_the_answers_change() -> None:
    """Kept minus dropped sums to the change, whatever mixture of signs the frame holds — this is completeness itself."""
    policy = _Linear(_weights(height=6, width=6)[..., :1])
    frames = _frames(height=6, width=6)[..., :1]
    observation = {"policy": torch.zeros(1, 4)}
    kept = pixel_weight(
        policy, observation, frames, method=METHOD_INTEGRATED_GRADIENTS, baseline="grey", ig_steps=8, sign="positive"
    )
    dropped = pixel_weight(
        policy, observation, frames, method=METHOD_INTEGRATED_GRADIENTS, baseline="grey", ig_steps=8, sign="negative"
    )
    assert float(kept.sum()) > 0.0 and float(dropped.sum()) > 0.0, "this frame holds both sides of the baseline"
    with torch.no_grad():
        change = float(policy({}, sensed={CAMERA_GROUP: frames})) - float(
            policy({}, sensed={CAMERA_GROUP: torch.full_like(frames, 0.5)})
        )
    assert float(kept.sum()) - float(dropped.sum()) == pytest.approx(change, abs=1e-4)


def test_the_sign_is_the_models_side_of_the_derivative() -> None:
    """A pixel that pushes the selected answer down is kept by ``negative`` and dropped by ``positive``.

    The answer is two rows reading the same pixels with the same weights, so the score (``l1`` over both) is a sum of
    magnitudes: with weights of both signs across the frame, the derivative itself has both signs, and that is the only
    situation in which this option says anything — a single-signed answer's gradient points one way for every pixel.
    """
    weights = _weights()
    weights[:, : _HEIGHT // 2, :, :] *= -1.0

    class _TwoRows(nn.Module):
        def __init__(self, weights: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("weights", weights)

        def forward(self, observation: Any, sensed: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
            images = _frames_of(sensed)
            # Offset by more than any read can reach, so the answer is positive whatever the frame is: the score is then
            # the plain sum of the two rows and its derivative has the sign of the weights themselves.
            read = (images * self.weights).sum(dim=(1, 2, 3, 4)) + 100.0
            return torch.stack([read, 2.0 * read], dim=1).unsqueeze(-1)

    policy = _TwoRows(weights)
    frames = _frames()
    observation = {"policy": torch.zeros(1, 4)}
    magnitude = pixel_weight(policy, observation, frames, method=METHOD_GRADIENT, sign="abs")
    negative = pixel_weight(policy, observation, frames, method=METHOD_GRADIENT, sign="negative")
    positive = pixel_weight(policy, observation, frames, method=METHOD_GRADIENT, sign="positive")
    assert float(negative.sum()) > 0.0 and float(positive.sum()) > 0.0
    assert torch.allclose(magnitude, positive + negative, atol=1e-6)
    assert float(negative[0, 0, 0, 0]) > 0.0, "the left half is the side that pushes the answer down"
    assert float(positive[0, 0, 0, 0]) == pytest.approx(0.0, abs=1e-6)


def test_the_reduction_across_channels_is_a_choice_between_the_strongest_and_the_average() -> None:
    """One pixel holds three weights; ``max`` reads the channel that matters and ``mean`` what the pixel did on average."""
    policy = _Linear(_weights())
    frames = _frames()
    strongest = pixel_weight(policy, {"policy": torch.zeros(1, 4)}, frames, method=METHOD_GRADIENT, reduce="max")
    average = pixel_weight(policy, {"policy": torch.zeros(1, 4)}, frames, method=METHOD_GRADIENT, reduce="mean")
    assert not torch.allclose(strongest, average)
    assert torch.allclose(average, _weights().mean(dim=-1), atol=1e-6)
    assert set(CHANNEL_REDUCTIONS) == {"max", "mean"}
    assert set(BASELINES) == {"black", "grey", "blur"}


# ------------------------------------------------------------------ the target, and the refusals


def test_a_target_reads_the_rows_and_channels_it_names() -> None:
    """One chunk is many numbers: the target says which of them the weight is of, and how they are reduced."""
    answer = torch.tensor([[[1.0, -2.0], [3.0, -4.0], [5.0, -6.0]]])
    assert answer_score(answer).tolist() == [21.0]
    assert answer_score(answer, Target(steps=(0,), actions=(0,))).tolist() == [1.0]
    assert answer_score(answer, Target(steps=(0,), actions=(1,))).tolist() == [2.0]
    assert answer_score(answer, Target(steps=(0, 1))).tolist() == [10.0]
    assert answer_score(answer, Target(score="max")).tolist() == [6.0]
    assert answer_score(answer, Target(score="l2")).tolist() == pytest.approx([(1 + 4 + 9 + 16 + 25 + 36) ** 0.5])
    tensor = torch.tensor([[[2.0]], [[3.0]]])
    assert answer_score(tensor, Target(actions=(0,))).tolist() == [2.0, 3.0]


def test_a_target_that_selects_nothing_or_too_far_is_refused() -> None:
    """An index past the answer would explain a zero rather than a part of the answer."""
    answer = torch.zeros(1, 2, 2)
    with pytest.raises(ValueError, match="past the answer"):
        answer_score(answer, Target(steps=(2,)))
    with pytest.raises(ValueError, match="past the answer"):
        answer_score(answer, Target(actions=(5,)))
    with pytest.raises(ValueError, match="explains nothing"):
        answer_score(answer, Target(steps=()))
    with pytest.raises(ValueError, match="score is one of"):
        Target(score="l3")
    with pytest.raises(ValueError, match="indices into the chunk"):
        Target(steps=(-1,))
    with pytest.raises(ValueError, match="three-dimensional"):
        answer_score(torch.zeros(2, 2))


def test_the_methods_the_baselines_and_the_signs_are_closed_sets() -> None:
    """Every name a command line carries is checked here rather than three layers down."""
    policy = _Linear(_weights())
    observation = {"policy": torch.zeros(1, 4)}
    frames = _frames()
    with pytest.raises(ValueError, match="method is one of"):
        pixel_weight(policy, observation, frames, method="gradient-of-everything")
    with pytest.raises(ValueError, match="baseline is one of"):
        pixel_weight(policy, observation, frames, baseline="white")
    with pytest.raises(ValueError, match="sign is one of"):
        pixel_weight(policy, observation, frames, sign="both")
    with pytest.raises(ValueError, match="channel reduction is one of"):
        pixel_weight(policy, observation, frames, reduce="median")
    with pytest.raises(ValueError, match="five-dimensional"):
        pixel_weight(policy, observation, _frames().to(torch.uint8))
    with pytest.raises(ValueError, match="at least one pixel"):
        pixel_weight(policy, observation, frames, method=METHOD_OCCLUSION, patch=0, chunk=1)
    with pytest.raises(ValueError, match="at least one variant"):
        pixel_weight(policy, observation, frames, method=METHOD_OCCLUSION, patch=2, stride=2, chunk=0)
    with pytest.raises(ValueError, match="sampled at least once"):
        pixel_weight(policy, observation, frames, method=METHOD_INTEGRATED_GRADIENTS, ig_steps=0)


def test_a_policy_whose_answer_does_not_read_its_frames_is_refused() -> None:
    """A constant answer is the one case where a gradient is not zero but absent, and it is said so in words."""

    class _Blind(nn.Module):
        def forward(self, observation: Any, sensed: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
            return torch.ones(observation["policy"].shape[0], 1, 1)

    with pytest.raises(ValueError, match="does not depend on the frames"):
        pixel_weight(_Blind(), {"policy": torch.zeros(1, 4)}, _frames(), method=METHOD_GRADIENT)


def test_a_training_loss_is_not_an_answer() -> None:
    """A policy handed demonstrated actions returns a loss, and a loss is not a thing to attribute."""

    class _Training(nn.Module):
        def forward(self, observation: Any, sensed: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
            return {"loss": torch.zeros(())}

    with pytest.raises(ValueError, match="training loss is not an answer"):
        pixel_weight(_Training(), {"policy": torch.zeros(1, 4)}, _frames(), method=METHOD_GRADIENT)


# ------------------------------------------------------------------ the real model


def _act(cameras: tuple[str, ...] = ("wrist", "scene"), *, observation_dim: int = 4) -> ACTPolicy:
    """Returns a tiny real ACT, read through the default ResNet at 64x64: a 2x2 feature grid per camera."""
    config = ACTConfig(
        observation_dim=observation_dim,
        action_dim=2,
        chunk_size=4,
        hidden_dim=8,
        nheads=2,
        dim_feedforward=16,
        encoder_layers=1,
        decoder_layers=1,
        latent_dim=2,
        dropout=0.0,
        cameras=cameras,
    )
    normalizer = Normalizer(
        torch.zeros(observation_dim), torch.ones(observation_dim), torch.zeros(2), torch.ones(2)
    )
    return ACTPolicy(config, normalizer, groups=("policy",)).eval()


@pytest.mark.parametrize("method", METHODS)
def test_every_method_returns_one_weight_per_camera_and_pixel_of_a_real_model(method: str) -> None:
    """The contract the tool is built on: the same shape whatever the method, on the frames' own grid."""
    policy = _act()
    frames = _frames(cameras=2, height=64, width=64)
    observation = {"policy": torch.zeros(1, 4)}
    weight = pixel_weight(policy, observation, frames, method=method, patch=32, stride=32, ig_steps=2)
    assert tuple(weight.shape) == (1, 2, 64, 64)
    assert bool(torch.isfinite(weight).all())
    assert float(weight.min()) >= 0.0, "a weight is a magnitude: the sign is the model's and is applied here"
    assert float(weight.max()) > 0.0, "an untrained model still reads its frames"


def test_the_attention_of_a_real_model_lands_on_its_encoders_own_grid() -> None:
    """The map is only a map if the cells are put back where the encoder had them, and this is where that is checked."""
    policy = _act()
    frames = _frames(cameras=2, height=64, width=64)
    with torch.no_grad():
        policy({"policy": torch.zeros(1, 4)}, sensed={CAMERA_GROUP: frames})
    policy.capture_attention = True
    try:
        with torch.no_grad():
            policy({"policy": torch.zeros(1, 4)}, sensed={CAMERA_GROUP: frames})
        maps = policy.camera_attention()
    finally:
        policy.capture_attention = False
    assert maps is not None and len(maps) == 2
    assert [tuple(mapping.shape) for mapping in maps] == [(1, 2, 2), (1, 2, 2)], "a stride-32 map of a 64x64 frame"
    assert policy.model._token_grids == ((2, 2), (2, 2))
    assert sum(float(mapping.sum()) for mapping in maps) <= 1.0 + 1e-5


def test_the_two_environments_of_a_batch_are_attributed_separately() -> None:
    """A weight is per environment: twenty worlds averaged into one map is a map of none of them."""
    policy = _act(cameras=("wrist",))
    frames = _frames(batch=2, cameras=1, height=64, width=64)
    weight = pixel_weight(policy, {"policy": torch.zeros(2, 4)}, frames, method=METHOD_GRADIENT)
    assert tuple(weight.shape) == (2, 1, 64, 64)
    assert not torch.allclose(weight[0], weight[1])
