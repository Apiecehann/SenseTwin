"""The encoder tier: how one sensor's data becomes the tokens a model's base reads.

A model's base - ACT's transformer - reads a **token sequence**, not a picture: a memory of ``(tokens, batch, hidden)``
that the decoder's cross-attention attends to. What turns a camera's frames into that sequence is an *encoder*, and this
module is the tier where an encoder is chosen, built, and (when it is not one of the two that ship) written by whoever
needs it.

Three ways to name one, and they are the same mechanism at three distances:

* **``resnet``** — the torchvision ResNet ACT's own configuration uses, which is the default and what every existing
  checkpoint was trained through (`policy.act.ACTConfig.backbone`);
* **``timm``** — any model in the ``timm`` catalogue (`timm.create_model`), **pretrained or random**, which is what makes
  a Vision Transformer, a ConvNeXt or a MobileNet one flag away, and which brings its own input size and input
  statistics with it;
* **``module.path:Attribute``** — a user's own block, resolved by import at build time, or an object registered under a
  name with :func:`register_encoder`. Nothing about this tier is closed: a block only has to subclass
  :class:`EncoderBlock` and answer for the four facts below.

**Every entry also names the group it arrives in** (:attr:`EncoderCfg.group`): a camera's frames are the group named
:data:`CAMERA_GROUP`, and any other group a task publishes is read the same way — one block per input, the group's own
channel count, the same preparation. That is the **sensor side** of a model (``docs/09-policy`` §12), and it is what
makes a camera one *kind* of sensor rather than the only thing this tier can read.

**What a block declares, and why each one is the block's and not the caller's.**

* ``channels`` — how many channels of sensor data it reads. The camera group carries three today
  (:mod:`tasks.mdp.cameras`), so a camera-group block that declares another count is refused where the frames would
  arrive, rather than failing inside a convolution an hour later. Any other group states its own count and nothing here
  assumes what it is; a single-channel sensor carried by the camera group would have to be carried by the observation
  term first, and this field is where that shows up.
* ``output_dim`` — the width of the tokens it emits, which is the transformer's ``hidden_dim``, because the decoder
  attends to them: a token of another width is not a token this model can read.
* ``mean``/``std`` — the statistics its own weights were fitted to. **These are the block's, not the run's**, and that is
  a measured correction rather than a preference: ``timm``'s own ``resnet18`` declares ImageNet's mean and standard
  deviation and its ``vit_tiny_patch16_224`` declares ``0.5``/``0.5`` — feeding the second the first's statistics is an
  input its pretrained weights were never fitted to, and a batch-normed backbone cannot see the difference (both are
  finite and both are centred). So the conversion from the renderer's bytes to a tensor happens inside the block
  (:meth:`EncoderBlock.prepare`, one implementation in :func:`policy.images.image_tensor`), and a block states whose
  statistics it is applying by declaring them.
* ``input_size`` — the pixel size the weights expect, or ``None`` for a block that reads any size. A Vision Transformer
  is fixed-size (its position embedding has one entry per patch), so the frames are resized to the model's own declared
  size unless the block is told not to; ACT's ResNet is fully convolutional and takes whatever the camera gives.

**Two output kinds, and one of them is not a grid.** A convolutional block returns a feature map, ``(batch, channels,
height, width)``, which is flattened into cells and given DETR's 2-D sine position embedding (:func:`_position_embedding`)
because a convolution is translation-equivariant and a learned absolute position would throw that away. A transformer
block returns a token sequence, ``(batch, tokens, features)``, and its own position embedding is **already added inside
the model** — so the encoder emits no positional embedding at all (``pos=None``) and the decoder adds zeros, which is a
statement rather than a gap: adding a second, sine, embedding on top of a learned one would count position twice.

**A checkpoint with a pretrained encoder loads with no network.** :func:`build_encoder` takes ``load_pretrained``, and
:func:`policy.checkpoint.load_policy` passes ``False``: the checkpoint carries every weight, including the pretrained
body's, so fetching them again only to overwrite them would make an offline evaluation depend on the hub. The download
happens once, at training time, and is what a sensor entry's ``pretrained: true`` asks for.

**Freezing is not the same as not training the block.** ``frozen`` keeps a pretrained *body* fixed and leaves the
projection into the transformer's width trainable, which is the linear-probe configuration: a frozen body plus a frozen
random projection would be a fixed random feature extractor, and no experiment wants that by accident. A block that does
not say how to freeze itself is refused rather than silently trained.

The encoder is a property of the **model**, not of the task: a task states which sensors exist
(``tasks.cfg.SensorsCfg``) and a model states how it reads them, so the same collected dataset can be trained through a
ResNet and through a pretrained ViT without the collection changing. See ``docs/09-policy`` §7b and §12.

The tier is one file per subject — :mod:`policy.encoders_contract` for the block contract,
:mod:`policy.encoders_config` for the sensor side of a configuration, :mod:`policy.encoders_blocks` for the blocks
that ship with the table of their names, and :mod:`policy.encoders_registry` for naming one — and this module
re-exports all of it, so every name a caller imported from ``policy.encoders`` is still importable from it.
"""

from __future__ import annotations

__all__ = [
    "BACKBONES",
    "CAMERA_GROUP",
    "ENCODERS",
    "EncoderBlock",
    "EncoderCfg",
    "EncoderOutput",
    "AudioMelEncoder",
    "DepthEncoder",
    "FrozenBatchNorm2d",
    "PointNetEncoder",
    "ResNetEncoder",
    "SensorsCfg",
    "TactileEncoder",
    "TimmEncoder",
    "Voxel3DEncoder",
    "build_encoder",
    "encoder_names",
    "register_encoder",
    "sensed_arrays",
]

from policy.encoders_blocks import (
    _KNOWN_BACKBONES,
    _flatten,
    _position_embedding,
    _timm,
    _torchvision,
    BACKBONES,
    ENCODERS,
    AudioMelEncoder,
    DepthEncoder,
    FrozenBatchNorm2d,
    PointNetEncoder,
    ResNetEncoder,
    TactileEncoder,
    TimmEncoder,
    Voxel3DEncoder,
)

from policy.encoders_config import CAMERA_GROUP, EncoderCfg, SensorsCfg, sensed_arrays

from policy.encoders_contract import EncoderBlock, EncoderOutput

from policy.encoders_registry import (
    EncoderBuilder,
    build_encoder,
    encoder_names,
    register_encoder,
    resolve_encoder,
)
