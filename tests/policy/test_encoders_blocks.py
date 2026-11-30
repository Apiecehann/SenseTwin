"""The two blocks that ship: the ResNet the checkpoints were trained through, and any model in timm's catalogue.

The ResNet is fully convolutional and reads whatever resolution the camera gives it; a timm model brings its own input
size and its own input statistics, and both are read from the model rather than assumed.
"""

from __future__ import annotations

import pytest

from policy.encoders import EncoderCfg, ResNetEncoder, TimmEncoder, build_encoder
from policy.images import IMAGENET_MEAN, IMAGENET_STD

from _encoders_scene import _VIT, _frames


_CNN = "resnet18"
"""A timm convolutional model: a stride-32 feature map and ImageNet's statistics."""


# ------------------------------------------------------------------ the two blocks themselves


def test_the_default_block_is_the_resnet_the_checkpoints_were_trained_through() -> None:
    """``resnet`` keeps the conversion it always had: any resolution, ImageNet's statistics, and DETR's sine positions.

    ``input_size`` is ``None`` because a ResNet is fully convolutional — the camera's own resolution is the one it reads,
    which is what the feature map's size and the sine table are computed from.
    """
    block = build_encoder(EncoderCfg(source="wrist", name="resnet", model="resnet18"), 8)
    assert isinstance(block, ResNetEncoder)
    assert (block.channels, block.output_dim) == (3, 8)
    assert block.mean == IMAGENET_MEAN and block.std == IMAGENET_STD
    assert block.input_size is None
    # 64x96 at a stride of 32 is a 2x3 feature map: six cells, and a position embedding of the same shape.
    encoded = block(block.prepare(_frames(1, 64, 96)))
    assert tuple(encoded.features.shape) == (1, 6, 8)
    assert encoded.pos is not None and tuple(encoded.pos.shape) == (1, 6, 8)


def test_the_resnet_block_refuses_a_model_and_a_channel_count_it_cannot_read() -> None:
    """Both are the torchvision path's own limits, and both have an encoder that does support them."""
    with pytest.raises(ValueError, match="no model"):
        build_encoder(EncoderCfg(source="wrist", name="resnet", model="resnet199"), 8)
    with pytest.raises(ValueError, match="three channels"):
        build_encoder(EncoderCfg(source="wrist", name="resnet", model="resnet18", in_chans=1), 8)


def test_the_timm_block_reads_the_models_own_size_and_statistics() -> None:
    """A ViT is fixed-size and its statistics are its own — measured, and not ImageNet's.

    This is the correction the tier exists for: ``vit_tiny_patch16_224`` declares ``0.5`` for both mean and standard
    deviation, so a conversion with one hard-coded ImageNet constant would feed it an input no pretrained weight was
    fitted to. The resize is the same statement one axis over: 224 pixels of patch grid is what its position embedding
    has an entry for.
    """
    pytest.importorskip("timm")
    block = build_encoder(EncoderCfg(source="wrist", name="timm", model=_VIT), 8)
    assert isinstance(block, TimmEncoder)
    assert block.input_size == (224, 224)
    assert block.mean == pytest.approx((0.5, 0.5, 0.5)) and block.std == pytest.approx((0.5, 0.5, 0.5))
    assert block.mean != pytest.approx(IMAGENET_MEAN), "normalised by ImageNet's statistics is the trap this closes"
    prepared = block.prepare(_frames(2, 32, 40))
    assert tuple(prepared.shape) == (2, 3, 224, 224), "frames of another size are resized to the model's own"
    encoded = block(prepared)
    assert tuple(encoded.features.shape) == (2, 196, 8), "14x14 patches, and the class token is not a sensor cell"
    assert encoded.pos is None, "a ViT's own position embedding is already in its features; ours would count it twice"


def test_the_timm_block_reads_a_feature_map_as_cells_with_sine_positions() -> None:
    """A convolutional timm model is the other output kind, and it is treated like the ResNet: a grid of cells."""
    pytest.importorskip("timm")
    block = build_encoder(EncoderCfg(source="scene", name="timm", model=_CNN), 8)
    assert block.input_size == (224, 224) and block.mean == pytest.approx(IMAGENET_MEAN)
    encoded = block(block.prepare(_frames(1, 64, 96)))
    assert tuple(encoded.features.shape) == (1, 49, 8), "224 pixels at a stride of 32 is a 7x7 map"
    assert encoded.pos is not None and tuple(encoded.pos.shape) == (1, 49, 8)


def test_a_model_that_reads_any_size_is_not_resized() -> None:
    """``resize=False`` is for a block made size-agnostic (``dynamic_img_size``, for one), and it is visible here."""
    pytest.importorskip("timm")
    block = build_encoder(EncoderCfg(source="wrist", name="timm", model=_VIT, resize=False), 8)
    assert block.input_size is None
    assert tuple(block.prepare(_frames(1, 32, 40)).shape) == (1, 3, 32, 40)


def test_the_timm_block_refuses_a_model_and_a_name_it_does_not_have() -> None:
    """No model named, and a model timm does not know: both name what was asked for rather than raising from timm."""
    pytest.importorskip("timm")
    with pytest.raises(ValueError, match="named by its model"):
        build_encoder(EncoderCfg(source="wrist", name="timm"), 8)
    with pytest.raises(ValueError) as error:
        build_encoder(EncoderCfg(source="wrist", name="timm", model="no_such_model_anywhere"), 8)
    assert "no_such_model_anywhere" in str(error.value), str(error.value)


def test_a_frozen_block_keeps_its_projection_trainable() -> None:
    """``frozen`` is about the body, and the projection into the transformer is always trained.

    A wholesale freeze would leave a *random* projection on top of a pretrained body when no pretrained weights were
    loaded, which is a fixed random feature extractor and not the linear probe the flag asks for.
    """
    pytest.importorskip("timm")
    block = build_encoder(EncoderCfg(source="wrist", name="timm", model=_VIT, frozen=True), 8)
    trainable = [parameter for parameter in block.parameters() if parameter.requires_grad]
    assert all(not parameter.requires_grad for parameter in block.body.parameters()), "the body is fixed"
    assert sum(parameter.numel() for parameter in trainable) == 192 * 8 + 8, "the projection's weight and bias"
    assert len(trainable) == 2
    unfrozen = build_encoder(EncoderCfg(source="wrist", name="timm", model=_VIT), 8)
    assert sum(1 for parameter in unfrozen.parameters() if parameter.requires_grad) > 2
