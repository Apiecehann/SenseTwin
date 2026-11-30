"""What a model reads: the one conversion from a dataset's bytes to the tensor an encoder prepares.

The dataset's frames are uint8 and the environment's observation row is already divided by 255, so the two producers
have to land on one tensor, with the encoder's own statistics as an argument rather than a constant.
"""

from __future__ import annotations

import pytest
import torch


# ------------------------------------------------------------------ what a model reads


def test_frames_become_the_channels_first_tensor_an_encoder_reads() -> None:
    """One conversion for both producers, with the statistics as an argument rather than a constant.

    The dataset's frames are bytes and the environment's observation row is already divided by 255, so the two dtypes
    have to land on one tensor: this is that tensor, and the numbers below are the arithmetic rather than a shape. The
    statistics are the *encoder's* (`policy.encoders.EncoderBlock.prepare`) and they are required, so a caller cannot
    apply one model's normalisation to another model's weights by saying nothing — measured, `timm`'s
    ``vit_tiny_patch16_224`` declares ``0.5`` where its ``resnet18`` declares ImageNet's numbers.
    """
    from policy.images import IMAGENET_MEAN, IMAGENET_STD, image_tensor

    white = torch.full((1, 2, 3, 3), 255, dtype=torch.uint8)
    values = image_tensor(white, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    assert tuple(values.shape) == (1, 3, 2, 3) and values.dtype == torch.float32
    for channel in range(3):
        assert float(values[0, channel, 0, 0]) == pytest.approx((1.0 - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel])

    # The same pixels as the environment holds them — a float already in [0, 1] — are the same tensor.
    assert torch.allclose(
        image_tensor(white.float() / 255.0, mean=IMAGENET_MEAN, std=IMAGENET_STD), values, atol=1e-6
    )
    # Another model's statistics are another tensor out of the same bytes, which is the whole reason for the argument.
    assert float(image_tensor(white, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))[0, 0, 0, 0]) == pytest.approx(1.0)
    # And a size is the other half of what a model declares: a fixed-size one resizes, the default ResNet does not.
    assert tuple(image_tensor(white, mean=IMAGENET_MEAN, std=IMAGENET_STD, size=(4, 6)).shape) == (1, 3, 4, 6)

    with pytest.raises(ValueError, match="batch, height, width, 3"):
        image_tensor(torch.zeros(1, 1, 2, 3, 3), mean=IMAGENET_MEAN, std=IMAGENET_STD)
    with pytest.raises(ValueError, match="one standard deviation per mean"):
        image_tensor(white, mean=IMAGENET_MEAN, std=(0.5, 0.5))
    with pytest.raises(ValueError, match="for these statistics"):
        image_tensor(torch.zeros(1, 2, 3, 1), mean=IMAGENET_MEAN, std=IMAGENET_STD)
