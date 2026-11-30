"""Frames into the tensor an encoder reads, on one definition of what that tensor is — and whose statistics it uses.

Two paths feed a model pictures and they arrive in different dtypes:

* a **dataset** holds the renderer's ``uint8`` frames (a LeRobot copy's videos, `docs/10-export` §5), one array per
  episode per view;
* a **run** holds the environment's observation row, which is the same pixels already divided by 255
  (:mod:`tasks.mdp.cameras`).

Three things happen between a frame and a model: channels-last becomes channels-first, bytes become ``[0, 1]`` floats,
and the frame is normalised. Writing that once, here, is what makes a policy trained on a dataset and a policy run in an
environment read the same picture out of the same bytes; two conversions would be two chances to disagree about the
constant, which no shape check and no loss curve can see.

**The statistics are the encoder's, and they are an argument rather than a constant.** Normalisation is not decoration:
a pretrained backbone was fitted to inputs of a particular scale and centre, and its own configuration states which.
Measured with ``timm`` (`docs/09-policy` §7b): its ``resnet18`` declares ImageNet's ``(0.485, 0.456, 0.406)`` and
``(0.229, 0.224, 0.225)``, and its ``vit_tiny_patch16_224`` declares ``0.5`` for both mean and standard deviation — so a
function with one hard-coded constant would be wrong for one of the two, silently, and a model normalised by the wrong
statistics still trains and still produces a finite loss. ``mean`` and ``std`` are therefore required keyword arguments
with no default: a caller has to say whose statistics it is applying, and the caller that knows is the encoder
(:class:`policy.encoders.EncoderBlock.prepare`), because the weights are what the statistics describe.

**Channels last in, channels first out.** Both producers hold a frame the way the renderer writes it — ``(batch, height,
width, channels)`` — and every model in the catalogue wants ``(batch, channels, height, width)``. The permute happens
once, here, rather than in every reader.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F

__all__ = ["IMAGENET_MEAN", "IMAGENET_STD", "image_tensor"]

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
"""Per-channel mean ACT's own preprocessing subtracts [-]. ImageNet's, to three decimals.

The torchvision ResNet encoder's statistics, and the reason the numbers are here rather than in `policy/images.py`'s
callers: a block declares its own, and this is the default encoder's declaration (`policy.encoders.ResNetEncoder`).
"""

IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
"""Per-channel standard deviation it divides by [-]. ImageNet's, to three decimals."""


def image_tensor(
    frames: Any,
    *,
    mean: Sequence[float],
    std: Sequence[float],
    size: tuple[int, int] | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Returns one camera's frames as the ``(batch, channels, height, width)`` float32 tensor a model reads.

    Args:
        frames: ``(batch, height, width, channels)``, either ``uint8`` — the renderer's own bytes, as a dataset holds
            them — or a float tensor already in ``[0, 1]``, as the environment's observation row is. Any other integer
            type is treated as bytes and any other float as already scaled, so the two producers do not need a flag.
        mean: Per-channel mean to subtract [-]; its length is the channel count.
        std: Per-channel standard deviation to divide by [-]; the same length.
        size: ``(height, width)`` to resize to, or ``None`` to keep the frames' own. A model with one position
            embedding per patch is fixed-size, and this is how its encoder says so.
        device: Where to put the result; ``None`` keeps the input's device.

    Returns:
        The normalised tensor, channels first, ``float32``.

    Raises:
        ValueError: If the frames are not four-dimensional with one channel per statistic, which is the one shape both
            producers have and the only one this conversion can mean anything for. A frame of another shape is a caller
            that meant something else, and the length check is what stops a three-channel model being handed one channel
            or a model's statistics being applied to a sensor they do not describe.
    """
    channels = len(mean)
    if channels != len(std):
        raise ValueError(f"normalisation needs one standard deviation per mean; got {channels} and {len(std)}")
    values = torch.as_tensor(frames)
    if values.ndim != 4 or int(values.shape[-1]) != channels:
        raise ValueError(
            f"frames are (batch, height, width, {channels}) for these statistics and these are {tuple(values.shape)}; "
            f"the conversion is one permute and one normalisation, so a frame of another shape is a caller that meant "
            f"something else"
        )
    scaled = values.to(device=device, dtype=torch.float32)
    if values.dtype == torch.uint8:
        scaled = scaled / 255.0
    # One contiguous permute: a non-contiguous view would make every convolution downstream re-stride its reads.
    stacked = scaled.permute(0, 3, 1, 2).contiguous()
    if size is not None and (int(stacked.shape[-2]), int(stacked.shape[-1])) != (int(size[0]), int(size[1])):
        # Resized before normalising rather than after: a bilinear weight sums to one per output pixel, so an affine
        # per-channel shift commutes with it exactly, and doing it first keeps the interpolation reading the [0, 1]
        # values the renderer meant.
        stacked = F.interpolate(
            stacked, size=(int(size[0]), int(size[1])), mode="bilinear", align_corners=False, antialias=True
        )
    stats_mean = torch.tensor(list(mean), device=stacked.device, dtype=stacked.dtype).view(1, channels, 1, 1)
    stats_std = torch.tensor(list(std), device=stacked.device, dtype=stacked.dtype).view(1, channels, 1, 1)
    return (stacked - stats_mean) / stats_std

