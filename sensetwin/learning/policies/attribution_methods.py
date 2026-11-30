"""The arithmetic behind one attribution: the target, the score reduction, and the five methods' own passes.

:mod:`policy.attribution` is the face: it holds the named sets and :func:`~policy.attribution.pixel_weight`, which
dispatches here. Every name below is re-exported there, so the path a caller imports from does not depend on which
side of the split a name lives on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from sensetwin.learning.policies.encoders import CAMERA_GROUP


SCORES = ("l1", "l2", "max")
"""How a :class:`Target`'s selected numbers become one scalar [-].

``l1`` sums their absolute values, ``l2`` takes their Euclidean norm and ``max`` takes the largest absolute one. All
three are non-negative, so a weight's sign is the model's and never the reduction's: a pixel that pushes the selected
action *up* and one that pushes it down are told apart by :data:`SIGNS` and not by an absolute value taken late.
"""


@dataclass(frozen=True, slots=True)
class Target:
    """Which part of a chunk's answer is being explained, and how it is reduced to one number.

    Attributes:
        steps: Rows of the chunk to read, or ``None`` for all of them. Row 0 is the action the runtime applies at this
            step and the last row is the model's guess furthest into the future, so "the pixels behind the motion about
            to happen" and "the pixels behind what it expects later" are two different selections.
        actions: Action channels to read, or ``None`` for all of them. Indices are the model's own column order, which
            the checkpoint names (``policy.base.ModelPolicyBase.action_names``).
        score: One of :data:`SCORES` — how the selected numbers become one scalar.
    """

    steps: tuple[int, ...] | None = None
    actions: tuple[int, ...] | None = None
    score: str = "l1"

    def __post_init__(self) -> None:
        if self.score not in SCORES:
            raise ValueError(f"a score is one of {list(SCORES)}; got {self.score!r}")
        for name, chosen in (("steps", self.steps), ("actions", self.actions)):
            if chosen is None:
                continue
            if not chosen:
                raise ValueError(f"a target that selects no {name} explains nothing; pass None for all of them")
            bad = [int(index) for index in chosen if int(index) < 0]
            if bad:
                raise ValueError(f"a target's {name} are indices into the chunk; got {bad}")


def answer_score(answer: torch.Tensor, target: Target | None = None) -> torch.Tensor:
    """Returns the scalar a weight explains, one per environment.

    Args:
        answer: ``(batch, chunk, action_dim)`` — the chunk the policy answered, in the units the environment reads (the
            denormalised one: a weight is explained in the units a person reads the answer in).
        target: Which rows and channels to read and how to reduce them; ``None`` for every row, every channel and
            ``l1``.

    Returns:
        ``(batch,)``.

    Raises:
        ValueError: If the answer is not three-dimensional, or the target names a row or a channel the answer does not
            have — naming both, because a target that silently selects nothing would explain a zero.
    """
    chosen = target or Target()
    if answer.ndim != 3:
        raise ValueError(f"an answer is three-dimensional, (batch, chunk, action_dim); got {tuple(answer.shape)}")
    steps = _indices(chosen.steps, int(answer.shape[1]), "steps", answer.device)
    actions = _indices(chosen.actions, int(answer.shape[2]), "actions", answer.device)
    picked = answer.index_select(1, steps).index_select(2, actions)
    if chosen.score == "l1":
        return picked.abs().sum(dim=(1, 2))
    if chosen.score == "l2":
        return picked.flatten(1).pow(2).sum(dim=1).sqrt()
    return picked.abs().amax(dim=(1, 2))


def _placed(frames: torch.Tensor, policy: Any) -> torch.Tensor:
    """Returns the frames where the policy's own weights are, moving them only if they are somewhere else.

    The runtime's controller hands a model frames that are already on the environment's device, so a model never has to
    move its own input; a caller that has read frames out of a *recording* has them on the host and a model loaded on a
    GPU, and the first convolution is where that disagreement would surface — as a type error three layers into a
    backbone rather than as a missing move. Doing it here is doing it at the seam: the observation is moved by the
    policy itself (``policy.base.ModelPolicyBase.observation_tensor``), and this is the same move for the other half of
    the input.
    """
    parameters = getattr(policy, "parameters", None)
    if not callable(parameters):
        return frames
    try:
        device = next(parameters()).device
    except StopIteration:  # pragma: no cover - a model with no parameters has no device to disagree about
        return frames
    return frames if frames.device == device else frames.to(device)


def _chunk(answer: Any) -> torch.Tensor:
    """Returns a policy's answer as a chunk, refusing a training loss by name.

    One policy answers one chunk when it is handed no demonstrated actions and returns ``{"loss", "l1", "kl"}`` when it
    is (``policy.act.ACTPolicy.forward``), so a dictionary arriving here is a caller that handed the model a chunk to
    train on. There is no pixel weight of a loss — it is a function of the whole demonstrated episode and not of the
    frames the environment is about to step with — and the refusal is what says so before the shape error would.
    """
    if not isinstance(answer, torch.Tensor):
        raise ValueError(
            f"a policy answers a chunk when it is handed no demonstrated actions and this one returned "
            f"{type(answer).__name__}; a training loss is not an answer to explain, and a caller that wants one has "
            f"handed the model a demonstrated chunk (policy.attribution explains an answer)"
        )
    return answer


def _answer(policy: Any, observation: Mapping[str, torch.Tensor], frames: torch.Tensor) -> torch.Tensor:
    """Returns the policy's answer for one batch of observations and frames, without keeping a graph."""
    with torch.no_grad():
        return _chunk(policy(observation, sensed={CAMERA_GROUP: frames}))


def _gradient(
    policy: Any, observation: Mapping[str, torch.Tensor], frames: torch.Tensor, *, target: Target | None
) -> torch.Tensor:
    """Returns ``d score / d pixel`` for one batch of frames, in the frames' own layout.

    The frames are a **fresh leaf**: the caller's tensor is not differentiated in place, so a tool that hands the same
    frames to several methods does not have to know which of them wrote a gradient into it. ``allow_unused`` turns "the
    answer does not depend on the frames" from a raise inside autograd into the named refusal below.
    """
    differentiable = frames.detach().clone().requires_grad_(True)
    answer = _chunk(policy(observation, sensed={CAMERA_GROUP: differentiable}))
    score = answer_score(answer, target)
    if not score.requires_grad:
        raise ValueError(
            "the answer does not depend on the frames, so no pixel has a weight; a model that reads no camera has "
            "nothing for this module to attribute (build it with cameras, or read the proprioception instead)"
        )
    gradient, = torch.autograd.grad(score.sum(), differentiable, allow_unused=True)
    if gradient is None:
        raise ValueError(
            "the frames are not on the path the answer came from, so no pixel has a weight; a model that concatenates "
            "its frames into a dead branch is a model whose pictures change nothing the environment reads"
        )
    return gradient


def _integrated_gradients(
    policy: Any,
    observation: Mapping[str, torch.Tensor],
    frames: torch.Tensor,
    *,
    baseline: str,
    steps: int,
    target: Target | None,
) -> torch.Tensor:
    """Returns the integrated gradient of the score from a baseline frame to this one, times their difference.

    The Riemann sum is taken at the **midpoint** of each interval, which is the rule that is exact for a linear model in
    one step and converges as ``steps ** -2`` for a smooth one: the left-endpoint rule is off by a whole interval's
    worth of curvature, and this method exists to be the one whose arithmetic is not the thing being read.
    """
    if steps < 1:
        raise ValueError(f"an integrated-gradients path is sampled at least once; got {steps} step(s)")
    reference = _baseline(frames, baseline)
    difference = (frames - reference).detach()
    alphas = (torch.arange(int(steps), dtype=frames.dtype, device=frames.device) + 0.5) / float(steps)
    # (steps, batch, cameras, height, width, channels): one forward and one backward pass per interpolation point.
    path = reference.unsqueeze(0) + alphas.view(-1, 1, 1, 1, 1, 1) * difference.unsqueeze(0)
    gradient = _gradient(
        policy, _repeat_observation(observation, int(steps)), path.reshape(-1, *frames.shape[1:]), target=target
    )
    return gradient.reshape(int(steps), *frames.shape).mean(dim=0) * difference


def _occlusion_weight(
    policy: Any,
    observation: Mapping[str, torch.Tensor],
    frames: torch.Tensor,
    reference: torch.Tensor,
    *,
    baseline: str,
    patch: int,
    stride: int,
    chunk: int,
    target: Target | None,
) -> torch.Tensor:
    """Returns the answer's drop when each block of **one camera's** frame is replaced by the baseline.

    The blocks are laid out on the frame's own pixel grid and each block's drop is written back into it **divided by the
    block's own pixel count**, so that a weight is a score *per pixel* like a gradient's is — a partition's weights then
    sum to the answer's whole change, and a coarse grid and a fine one are read on the same scale. Overlapping blocks are
    averaged over the pixels they share, so a weight is always "the mean per-pixel drop of hiding this pixel as part of
    some block" rather than "the drop of the last block that happened to cover it".

    A block is hidden in **one camera**: two views are two sensors, so hiding a rectangle in both at once measures the
    answer's dependence on the *pair* and reporting that number under either view's pixels would attribute one camera's
    dependence to the other. Every camera is therefore its own experiment, which is why this method costs one forward
    pass per block per camera.
    """
    if patch < 1 or stride < 1:
        raise ValueError(
            f"an occluded block is at least one pixel across and advances by at least one; got {patch} and {stride}"
        )
    if chunk < 1:
        raise ValueError(f"the occlusion method hands the model at least one variant at a time; got chunk={chunk}")
    batch, cameras, height, width = frames.shape[:4]
    rows = _blocks(int(height), int(patch), int(stride))
    columns = _blocks(int(width), int(patch), int(stride))
    hidden = _baseline(frames, baseline)
    area = float(int(patch) * int(patch))
    total = frames.new_zeros((batch, int(cameras), int(height), int(width)))
    covered = frames.new_zeros((1, int(cameras), int(height), int(width)))
    positions = [(camera, top, left) for camera in range(int(cameras)) for top in rows for left in columns]
    with torch.no_grad():
        for start in range(0, len(positions), int(chunk)):
            group = positions[start : start + int(chunk)]
            # The variants are flattened variant-major, so variant `index`'s rows are `index * batch` onwards: one
            # (camera, block) pair per variant, and every environment's own frame under it.
            variants = frames.repeat(len(group), 1, 1, 1, 1)
            for index, (camera, top, left) in enumerate(group):
                variants[index * batch : (index + 1) * batch, camera, top : top + int(patch), left : left + int(patch)] = (
                    hidden[:, camera, top : top + int(patch), left : left + int(patch)]
                )
            answer = policy(_repeat_observation(observation, len(group)), sensed={CAMERA_GROUP: variants})
            drop = (reference.unsqueeze(0) - answer_score(answer, target).view(len(group), batch)).transpose(0, 1)
            for index, (camera, top, left) in enumerate(group):
                total[:, camera, top : top + int(patch), left : left + int(patch)] += (
                    drop[:, index].view(batch, 1, 1) / area
                )
                covered[:, camera, top : top + int(patch), left : left + int(patch)] += 1.0
    return total / covered


def _attention_weight(
    policy: Any, observation: Mapping[str, torch.Tensor], frames: torch.Tensor
) -> torch.Tensor:
    """Returns each camera's attention as a map on that camera's own pixels.

    The model's map is one number per feature cell (:meth:`policy.act.ACT.camera_attention`), and it is put back on the
    picture by nearest-neighbour upsampling: the cell *is* the region it covers, so interpolating between cells would
    invent a gradient the model never expressed.
    """
    if not hasattr(policy, "camera_attention"):
        raise ValueError(
            f"the attention method needs a model that captures its own cross-attention, and {type(policy).__name__} has "
            f"no camera_attention(); the gradient methods need nothing from the model but that it is differentiable"
        )
    was_training = policy.training
    policy.eval()
    policy.capture_attention = True
    try:
        with torch.no_grad():
            policy(observation, sensed={CAMERA_GROUP: frames})
            maps = policy.camera_attention()
    finally:
        policy.capture_attention = False
        policy.train(was_training)
    if maps is None:
        raise ValueError(
            "the model captured no cross-attention, so there is no map to lay on the picture; a model built without "
            "cameras has no image attention to read"
        )
    batch, cameras, height, width = frames.shape[:4]
    if len(maps) != cameras:
        raise ValueError(
            f"the model reads {cameras} camera(s) and captured {len(maps)} attention map(s); the two have to be the "
            f"same list for a map to be assigned to a frame"
        )
    out = [
        F.interpolate(mapping.detach().float().unsqueeze(1), size=(int(height), int(width)), mode="nearest").squeeze(1)
        for mapping in maps
    ]
    return torch.stack(out, dim=1).reshape(batch, cameras, int(height), int(width)).abs()


def _baseline(frames: torch.Tensor, kind: str) -> torch.Tensor:
    """Returns the reference frame a baseline name stands for, in the frames' own layout.

    ``blur`` is a box filter rather than a Gaussian one because it costs nothing and because what a baseline has to be is
    *uninformative*, not pretty: pooling by an eighth of the height and expanding back keeps every large shape in place
    and removes the detail that distinguishes one object from another at this scale.
    """
    batch, cameras, height, width, channels = frames.shape
    if kind == "black":
        return torch.zeros_like(frames)
    if kind == "grey":
        return torch.full_like(frames, 0.5)
    kernel = max(2, int(height) // 8)
    planes = frames.reshape(batch * cameras, int(height), int(width), channels).permute(0, 3, 1, 2)
    pooled = F.avg_pool2d(planes, kernel_size=kernel, stride=kernel, ceil_mode=True)
    back = F.interpolate(pooled, size=(int(height), int(width)), mode="nearest").permute(0, 2, 3, 1)
    return back.reshape(batch, cameras, int(height), int(width), channels)


def _repeat_observation(observation: Mapping[str, torch.Tensor], times: int) -> dict[str, torch.Tensor]:
    """Returns the observation repeated ``times`` along its batch axis, in order."""
    if times < 1:
        raise ValueError(f"an observation is repeated at least once; got {times}")
    return {name: value.repeat(times, *([1] * (value.dim() - 1))) for name, value in observation.items()}


def _blocks(extent: int, patch: int, stride: int) -> list[int]:
    """Returns the offsets a block starts at along one axis; the last one is pulled back to fit inside ``extent``.

    The pull-back is what makes a block grid cover the frame's *edge*: a frame whose height is not a whole number of
    blocks otherwise leaves its last few pixel rows out of every block, and a pixel no block covers is a pixel with no
    weight and a picture with an unexplained stripe down its side.
    """
    if patch >= extent:
        return [0]
    offsets = list(range(0, extent - patch + 1, stride))
    last = extent - patch
    if offsets[-1] != last:
        offsets.append(last)
    return offsets


def _keep_sign(values: torch.Tensor, sign: str) -> torch.Tensor:
    """Returns the side of ``values`` a sign name asks for, as a magnitude."""
    if sign == "abs":
        return values.abs()
    if sign == "positive":
        return values.clamp(min=0.0)
    return (-values).clamp(min=0.0)


def _reduce_channels(values: torch.Tensor, reduce: str) -> torch.Tensor:
    """Returns ``(batch, cameras, height, width)`` from a per-channel weight."""
    return values.amax(dim=-1) if reduce == "max" else values.mean(dim=-1)


def _indices(chosen: Sequence[int] | None, extent: int, name: str, device: torch.device) -> torch.Tensor:
    """Returns a selection along one axis, or every index when nothing was chosen."""
    if chosen is None:
        return torch.arange(extent, dtype=torch.int64, device=device)
    out_of_range = [int(index) for index in chosen if int(index) >= extent]
    if out_of_range:
        raise ValueError(
            f"the target's {name} {out_of_range} are past the answer's own {extent}; an index that selects nothing "
            f"would explain a zero rather than a part of the answer"
        )
    return torch.tensor([int(index) for index in chosen], dtype=torch.int64, device=device)
