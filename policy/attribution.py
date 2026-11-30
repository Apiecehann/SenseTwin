"""What a model's answer owes to each pixel: the number a picture of the weights is made of.

A model that reads frames decides *something* per pixel and nothing in a checkpoint says what. This module is the one
answer to "how much did that pixel matter", asked several ways, because the ways are different questions:

* :data:`METHOD_GRADIENT` — ``|d s / d pixel|``, the local derivative of the model's answer with respect to the frame.
  It is the default because it is the cheapest honest number there is: one forward and one backward pass, no baseline to
  choose and no assumption about the model beyond that it is differentiable. It is also the one whose reading is easiest
  to get wrong, and the two things to hold on to are that a **gradient is local** — it says what a hair's change to this
  pixel would do to this answer *at this frame*, not what the pixel is worth in general — and that a network is
  **saturating**: a pixel a ReLU has already switched off has a zero gradient and can still be the reason the answer is
  what it is.
* :data:`METHOD_GRADIENT_INPUT` — ``|pixel * d s / d pixel|``. The same derivative multiplied by the input, which is
  zero for a black pixel whatever the derivative says, and is the cheapest attribution that is faithful to the input
  rather than only to the slope.
* :data:`METHOD_INTEGRATED_GRADIENTS` — the integral of the gradient along the straight path from a **baseline** frame to
  this one, times their difference. It is the answer to the gradient's saturation problem: it adds up every scale between
  "nothing to see" and this frame, and it satisfies completeness (the weights sum to the answer's change from the
  baseline), which neither of the two above does. It costs ``ig_steps`` forward and backward passes, and it inherits the
  baseline's arbitrariness: what "nothing to see" means is a choice, and this module makes the caller state it
  (:data:`BASELINES`).
* :data:`METHOD_OCCLUSION` — hide a block of the frame behind the baseline and measure how much of the answer goes away.
  No derivative, no saturation, no local approximation: it asks the model directly, and it is the method a person who
  does not trust gradients should reach for. It is also the coarsest — one number per block — and the most expensive,
  one forward pass per block.
* :data:`METHOD_ATTENTION` — not an attribution of the *answer* at all, but the model's own cross-attention over each
  camera's feature cells (:meth:`policy.act.ACT.camera_attention`), laid back onto the picture. It costs one forward pass
  and it is what the model "looks at" by its own account; it is a *different kind of claim* from the four above, because
  attention being high somewhere is not evidence that the pixels there changed the answer. It is non-negative by
  construction (a softmax over the memory), so :data:`SIGNS` does not apply to it.

**What is returned, and what is not.** Every method returns a weight **per pixel**, on the frames' own grid, in the
units of the score's own change — not scaled to ``[0, 1]`` and not coloured. Turning a weight into a picture is a
display decision with a scale, a normalisation and possibly a colormap in it, and it belongs to whoever is drawing
(``tools/saliency_from_recording.py``). A method that computes its weight coarsely — occlusion per block, attention per
feature cell — returns it **constant within that block**, so a blocky picture is the method's own resolution showing
through rather than a smoothing this module invented. One consequence of the sign choice is worth stating plainly:
completeness is a property of the *signed* attribution, and what comes back is a magnitude unless the caller keeps one
side (:data:`SIGNS`), so a picture of magnitudes does not sum to the answer's change — the sum of the kept side minus the
sum of the dropped one does.

**What is explained.** Not "the answer" but a scalar built from it: a chunk of ``chunk_size`` actions over ``action_dim``
channels is not one number, and ``d s / d pixel`` needs one. :class:`Target` says which rows of the chunk and which
action channels are read and how they are reduced, so that "the pixels that move the gripper" and "the pixels that move
joint 3 in the step about to be applied" are two stated questions instead of two readings of one default.

**The batch axis is kept.** One weight per environment, per camera, per pixel, because the environments of a wave are
different worlds: a map over twenty of them averaged together is a map of none, and an analysis that wanted the average
can take it. ``ACT.attention_shares`` makes the opposite choice for its one number per sensor, and says so.

The tensor this module differentiates is a **leaf of its own** (a clone with ``requires_grad``), so handing the same
frames to several methods does not depend on which of them ran first.

The module is the public face of a split: the named sets and :func:`pixel_weight` are here, and the target, the
score reduction and the five methods' own arithmetic are in :mod:`policy.attribution_methods`, whose every name is
re-exported here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from policy.encoders import CAMERA_GROUP

__all__ = [
    "BASELINES",
    "METHODS",
    "METHOD_ATTENTION",
    "METHOD_GRADIENT",
    "METHOD_GRADIENT_INPUT",
    "METHOD_INTEGRATED_GRADIENTS",
    "METHOD_OCCLUSION",
    "SCORES",
    "SIGNS",
    "Target",
    "answer_score",
    "pixel_weight",
]

from policy.attribution_methods import (
    SCORES,
    Target,
    _answer,
    _attention_weight,
    _baseline,
    _blocks,
    _chunk,
    _gradient,
    _indices,
    _integrated_gradients,
    _keep_sign,
    _occlusion_weight,
    _placed,
    _reduce_channels,
    _repeat_observation,
    answer_score,
)

METHOD_GRADIENT = "gradient"
"""``|d s / d pixel|``. The default: one backward pass, no baseline, no assumption beyond differentiability."""

METHOD_GRADIENT_INPUT = "gradient-input"
"""``|pixel * d s / d pixel|``: the derivative weighted by what the pixel is, which is zero where the frame is black."""

METHOD_INTEGRATED_GRADIENTS = "integrated-gradients"
"""The gradient integrated from a baseline frame to this one, times their difference: complete, and ``ig_steps`` times
the cost (Sundararajan, Taly and Yan, *Axiomatic Attribution for Deep Networks*, 2017)."""

METHOD_OCCLUSION = "occlusion"
"""The answer's drop when a block of the frame is replaced by the baseline: model-agnostic, coarse, one pass per block."""

METHOD_ATTENTION = "attention"
"""The decoder's own cross-attention over each camera's feature cells, laid back onto the picture: one pass, and a claim
about where the model read rather than about what moved the answer."""

METHODS: tuple[str, ...] = (
    METHOD_GRADIENT,
    METHOD_GRADIENT_INPUT,
    METHOD_INTEGRATED_GRADIENTS,
    METHOD_OCCLUSION,
    METHOD_ATTENTION,
)
"""Every weight this module computes, in the order a command line should show them [-]. Gradient first: it is the one
that needs nothing chosen for it."""

SIGNS = ("abs", "positive", "negative")
"""Which side of the derivative to keep [-].

``abs`` is the magnitude of the influence, ``positive`` keeps the pixels that increase the selected answer and
``negative`` the ones that decrease it — the two halves of an explanation that a magnitude alone merges.
"""

BASELINES = ("black", "grey", "blur")
"""What "nothing to see" means for the methods that need a reference frame [-].

``black`` is the renderer's own zero, ``grey`` its mid-value, and ``blur`` is this frame with its detail removed — a box
filter the size of an eighth of its height, which keeps the scene's layout and drops what is *in* it. No baseline is
right in general: a frame that is mostly black makes ``black`` a weak reference and a frame with no layout makes ``blur``
one, which is why the choice is the caller's and is not defaulted here.
"""

CHANNEL_REDUCTIONS = ("max", "mean")
"""How one pixel's per-channel weights become one number [-]: its strongest channel, or the average of the three."""


def pixel_weight(
    policy: Any,
    observation: Mapping[str, torch.Tensor],
    frames: torch.Tensor,
    *,
    method: str = METHOD_GRADIENT,
    target: Target | None = None,
    baseline: str = "grey",
    ig_steps: int = 16,
    patch: int = 30,
    stride: int = 30,
    chunk: int = 8,
    sign: str = "abs",
    reduce: str = "max",
) -> torch.Tensor:
    """Returns how much each pixel of each camera's frame mattered to the policy's answer.

    The policy is called exactly as the runtime calls it — ``policy(observation, sensed={"camera": frames})``, with the
    frames in the renderer's own layout — so the weight is of the *model's own* input path: whatever the encoders do to
    the frames (rescale, resize, normalise) happens inside and is differentiated through, rather than being
    re-implemented here and having to agree with it.

    Args:
        policy: The model policy, in evaluation mode (``policy.checkpoint.load_policy``).
        observation: Group name to a ``(batch, dim)`` tensor, as :meth:`policy.adapter.ModelController.observation`
            returns it.
        frames: ``(batch, cameras, height, width, channels)`` float in ``[0, 1]`` — the renderer's own layout. Integer
            frames are refused rather than cast: a gradient needs a float to differentiate, and a byte tensor cast
            quietly would be a weight nobody could trace back to the pixels it came from. The frames are moved to the
            policy's own device, which is the move the runtime's controller has already made when it hands a model its
            input, so a caller that read them off a recording does not have to know where the model was loaded.
        method: One of :data:`METHODS`.
        target: Which part of the answer to explain; ``None`` for every row, every channel and ``l1``.
        baseline: One of :data:`BASELINES`; used by the integrated-gradients and occlusion methods and ignored by the
            others.
        ig_steps: How many points the integrated-gradients path is sampled at. More is a better integral and more passes.
        patch: Side of one occluded block, in pixels.
        stride: Distance between two occluded blocks, in pixels. Equal to ``patch`` is a partition of the frame; less is
            overlapping blocks, whose weights are averaged over the pixels they share.
        chunk: How many occluded variants are handed to the model at once; only the occlusion method's memory depends on
            it.
        sign: One of :data:`SIGNS` — which side of the derivative to keep.
        reduce: One of :data:`CHANNEL_REDUCTIONS` — how a pixel's per-channel weights become one number. A weight with no
            channel axis of its own (occlusion, attention) is already one number per pixel and is not reduced again.

    Returns:
        ``(batch, cameras, height, width)``, non-negative, in the units of :func:`answer_score`'s change per pixel. A
        method that computed it coarsely is constant within the block or feature cell it was computed on.

    Raises:
        ValueError: If the frames are not a five-dimensional float tensor, the method, baseline, sign or reduction is
            not one of the named sets, a method's own setting cannot describe this frame, or the answer does not depend
            on the frames at all — each naming what it got.
    """
    if method not in METHODS:
        raise ValueError(f"a method is one of {list(METHODS)}; got {method!r}")
    if baseline not in BASELINES:
        raise ValueError(f"a baseline is one of {list(BASELINES)}; got {baseline!r}")
    if sign not in SIGNS:
        raise ValueError(f"a sign is one of {list(SIGNS)}; got {sign!r}")
    if reduce not in CHANNEL_REDUCTIONS:
        raise ValueError(f"a channel reduction is one of {list(CHANNEL_REDUCTIONS)}; got {reduce!r}")
    values = frames if isinstance(frames, torch.Tensor) else torch.as_tensor(frames)
    if values.ndim != 5 or not values.is_floating_point():
        raise ValueError(
            f"frames are five-dimensional (batch, cameras, height, width, channels) floats in [0, 1] — the layout the "
            f"renderer writes and the one an encoder's prepare() reads; got {tuple(values.shape)} of {values.dtype}. "
            f"An integer tensor is refused rather than cast: a gradient needs a float to be taken with respect to, and a "
            f"cast would leave the weight attached to a copy rather than to the pixels"
        )
    values = _placed(values, policy)
    if method == METHOD_ATTENTION:
        return _attention_weight(policy, observation, values)
    if method == METHOD_OCCLUSION:
        reference = answer_score(_answer(policy, observation, values), target)
        return _keep_sign(
            _occlusion_weight(
                policy, observation, values, reference, baseline=baseline, patch=patch, stride=stride, chunk=chunk,
                target=target,
            ),
            sign,
        )
    if method == METHOD_INTEGRATED_GRADIENTS:
        raw = _integrated_gradients(policy, observation, values, baseline=baseline, steps=ig_steps, target=target)
    else:
        raw = _gradient(policy, observation, values, target=target)
        if method == METHOD_GRADIENT_INPUT:
            raw = raw * values.detach()
    return _reduce_channels(_keep_sign(raw, sign), reduce)
