"""The blocks that ship, and the table of their names.

`ResNetEncoder` is the default every existing checkpoint was trained through and `TimmEncoder` is any model in timm's
catalogue, pretrained or random; `FrozenBatchNorm2d`, `_position_embedding` and `_flatten` are what the two share, and
`BACKBONES` and `ENCODERS` are the names a configuration may use. They are separate from the contract a block satisfies
and from the configuration that names one because building a block imports torchvision or timm and the tier does not.
"""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn
import torch.nn.functional as F

from sensetwin.learning.policies.encoders_contract import EncoderBlock, EncoderOutput
from sensetwin.learning.policies.images import IMAGENET_MEAN, IMAGENET_STD

if TYPE_CHECKING:
    from sensetwin.learning.policies.encoders_config import EncoderCfg
    from sensetwin.learning.policies.encoders_registry import EncoderBuilder


# ---------------------------------------------------------------------------- the two that ship

_KNOWN_BACKBONES: dict[str, str] = {
    "resnet18": "ResNet18_Weights",
    "resnet34": "ResNet34_Weights",
    "resnet50": "ResNet50_Weights",
    "resnet101": "ResNet101_Weights",
}
"""ResNet names and the torchvision weight enum each one's pretrained form is named by."""

BACKBONES: tuple[str, ...] = tuple(_KNOWN_BACKBONES)
"""The torchvision ResNets the default encoder can be built on [-], by the name a caller passes.

Public so that a command line's choices are this list rather than a copy of it: a flag with its own list of names would
be a second answer to "which ResNets exist", and the wrong one. A *timm* model is named by timm's own catalogue and is
not restricted to this list.
"""


def _torchvision():
    """Imports ``torchvision``, naming the package when it is missing.

    Raises:
        ImportError: If ``torchvision`` is not importable, which only the image path needs.
    """
    try:
        import torchvision
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"an ACT with cameras needs torchvision for its image backbone, which is not importable: {exc}; "
            f"a state-only ACT (cameras=()) needs only torch"
        ) from exc
    return torchvision


@functools.lru_cache(maxsize=4)
def _cached_torchvision_resnet_sd(name: str) -> dict[str, torch.Tensor]:
    """Loads torchvision pretrained ResNet state_dict once per process into CPU RAM."""
    torchvision = _torchvision()
    weights = getattr(torchvision.models, _KNOWN_BACKBONES[name]).DEFAULT
    sd = weights.get_state_dict(progress=False, check_hash=True)
    return {k: v.detach().cpu().clone() for k, v in sd.items() if not k.endswith("num_batches_tracked")}


def _build_resnet18_stage2_body(
    in_chans: int,
    *,
    pretrained: bool,
    first_stride: tuple[int, int] = (2, 2),
    channel_mode: str = "repeat",
    pool: nn.Module | None = None,
) -> nn.Sequential:
    """Builds a ResNet-18 `conv1..layer2` (`128` channels, `FrozenBatchNorm2d`) body with identical keys for `pretrained=True/False`."""
    torchvision = _torchvision()
    base = torchvision.models.resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
    conv1 = nn.Conv2d(int(in_chans), 64, kernel_size=7, stride=first_stride, padding=3, bias=False)
    maxpool: nn.Module = (
        nn.MaxPool2d(kernel_size=(3, 1), stride=(2, 1), padding=(1, 0))
        if first_stride[1] == 1
        else base.maxpool
    )
    if pretrained:
        sd = _cached_torchvision_resnet_sd("resnet18")
        base_own = base.state_dict()
        base.load_state_dict({k: v.clone() for k, v in sd.items() if k in base_own}, strict=False)
        w3 = sd["conv1.weight"]  # (64, 3, 7, 7)
        with torch.no_grad():
            if int(in_chans) == 3:
                conv1.weight.copy_(w3)
            elif channel_mode == "sum" and int(in_chans) == 1:
                conv1.weight.copy_(w3.sum(dim=1, keepdim=True))
            elif int(in_chans) % 3 == 0:
                reps = int(in_chans) // 3
                conv1.weight.copy_(w3.repeat(1, reps, 1, 1) / float(reps))
            else:
                w_mean = w3.mean(dim=1, keepdim=True)
                conv1.weight.copy_(w_mean.repeat(1, int(in_chans), 1, 1) * (3.0 / float(in_chans)))
    layers: list[nn.Module] = [conv1, base.bn1, base.relu, maxpool, base.layer1, base.layer2]
    if pool is not None:
        layers.append(pool)
    return nn.Sequential(*layers)


def _timm():
    """Imports ``timm``, naming the package when it is missing.

    Raises:
        ImportError: If ``timm`` is not importable, which only a model built on it needs. It is an optional dependency
            (`docs/01-dependencies`): the default encoder is torchvision's and needs no timm at all.
    """
    try:
        import timm
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"the timm encoder needs the timm package, which is not importable: {exc}; the default encoder is "
            f"torchvision's resnet, and a user's own block is reached by 'module.path:Attribute'"
        ) from exc
    return timm


class FrozenBatchNorm2d(nn.Module):
    """Batch normalisation with fixed statistics and affine parameters, as DETR uses for a frozen backbone.

    Torchvision takes this as a ``norm_layer`` factory, so it is constructed with a channel count. The parameters are
    still learned; only the *statistics* are fixed, which is the point: a backbone whose running statistics were
    estimated from a few thousand frames of one task is a source of drift that has nothing to do with the policy.

    Args:
        channels: Feature channels [-].
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Returns the values normalised by the fixed statistics.

        Args:
            values: ``(batch, channels, height, width)``.

        Returns:
            The same shape.
        """
        weight = self.weight.reshape(1, -1, 1, 1)
        bias = self.bias.reshape(1, -1, 1, 1)
        mean = self.running_mean.reshape(1, -1, 1, 1)
        variance = self.running_var.reshape(1, -1, 1, 1)
        scale = weight * (variance + 1e-5).rsqrt()
        return values * scale + (bias - mean * scale)


def _position_embedding(features: torch.Tensor) -> torch.Tensor:
    """Returns DETR's 2-D sine position embedding of a feature map.

    Half the channels encode the row and half the column, each as a sine/cosine pair over a geometric ladder of
    frequencies normalised to the feature map's own size - so the embedding says *where in this map* a cell is, and a
    convolution's translation equivariance is not thrown away by a learned absolute position.

    Args:
        features: ``(batch, hidden, height, width)``.

    Returns:
        ``(batch, hidden, height, width)``, in the features' dtype.
    """
    batch, hidden, height, width = features.shape
    half = hidden // 2
    scale = 2.0 * math.pi
    omega = 10000.0 ** (2.0 * (torch.arange(half, dtype=torch.float32, device=features.device) // 2) / half)
    rows = (torch.arange(height, dtype=torch.float32, device=features.device) + 1.0) / (height + 1e-6) * scale
    columns = (torch.arange(width, dtype=torch.float32, device=features.device) + 1.0) / (width + 1e-6) * scale
    embedding = []
    for coordinate in (rows, columns):
        phase = coordinate[:, None] / omega[None, :]
        embedding.append(torch.stack([phase[:, 0::2].sin(), phase[:, 1::2].cos()], dim=-1).flatten(1))
    vertical, horizontal = embedding
    pos = torch.cat(
        [
            vertical[:, None, :].expand(height, width, half),
            horizontal[None, :, :].expand(height, width, half),
        ],
        dim=-1,
    )
    return pos.permute(2, 0, 1).unsqueeze(0).to(dtype=features.dtype).expand(batch, -1, -1, -1)


def _flatten(features: torch.Tensor) -> torch.Tensor:
    """Returns a ``(batch, hidden, height, width)`` map as ``(cells, batch, hidden)``.

    Args:
        features: The feature map.

    Returns:
        The flattened sequence, cells in row-major order.
    """
    batch, hidden, height, width = features.shape
    return features.reshape(batch, hidden, height * width).permute(2, 0, 1)


class ResNetEncoder(EncoderBlock):
    """The default encoder: a torchvision ResNet's last feature map, projected to the transformer's width.

    Frozen batch normalisation, as ACT's own backbone uses: the demonstrations here number in the tens, and a batch norm
    whose running statistics are estimated from a few thousand frames is a source of drift that has nothing to do with
    the policy. The ResNet is fully convolutional, so it reads whatever resolution the camera gives and its position
    embedding is DETR's sine table rather than a learned one - which is why ``input_size`` is ``None`` here and not the
    model's nominal 224.

    ``torchvision`` is imported **inside** :meth:`__init__`` and nowhere else, the same way the export writers import
    their format's library: the state-only ACT, which is the one this environment can run end to end, must not require
    an image library to be importable at all.

    Args:
        config: Which ResNet, whether it starts pretrained, and how many channels it reads (three).
        hidden_dim: Width of the tokens it emits [-].

    Raises:
        ValueError: If the model is not a torchvision ResNet this tier knows, or the channel count is not three — a
            torchvision ResNet's first convolution is built for three channels, and the ``timm`` encoder is the one that
            takes an arbitrary count.
    """

    def __init__(self, config: EncoderCfg, hidden_dim: int) -> None:
        super().__init__()
        name = str(config.model)
        if name not in _KNOWN_BACKBONES:
            raise ValueError(
                f"the resnet encoder has no model {name!r}; known: {sorted(_KNOWN_BACKBONES)}. A timm model is named "
                f"by the timm encoder (name='timm')"
            )
        if int(config.in_chans) != 3:
            raise ValueError(
                f"the torchvision ResNet encoder reads three channels and this one is configured for {config.in_chans}; "
                f"a block that takes another count is the timm encoder (in_chans) or a user's own "
                f"(policy/encoders.py)"
            )
        torchvision = _torchvision()
        from torchvision.models.feature_extraction import create_feature_extractor

        model = getattr(torchvision.models, name)(weights=None, norm_layer=FrozenBatchNorm2d)
        if config.pretrained:
            sd = _cached_torchvision_resnet_sd(name)
            own = model.state_dict()
            model.load_state_dict({k: v.clone() for k, v in sd.items() if k in own}, strict=False)
        self.pretrained_source = f"torchvision:{_KNOWN_BACKBONES[name]}" if config.pretrained else "scratch"
        self.body = create_feature_extractor(model, return_nodes={"layer4": "0"})
        channels = 512 if name in ("resnet18", "resnet34") else 2048
        self.project = nn.Conv2d(channels, int(hidden_dim), kernel_size=1)
        self.channels = int(config.in_chans)
        self.output_dim = int(hidden_dim)
        self.mean = tuple(IMAGENET_MEAN)
        self.std = tuple(IMAGENET_STD)
        self.input_size = None

    def forward(self, values: torch.Tensor) -> EncoderOutput:
        """Returns the projected feature map's cells and DETR's sine position embedding.

        Args:
            values: ``(batch, 3, height, width)``.

        Returns:
            ``(batch, cells, hidden)`` for the features and the same for their positions, with the feature map's own
            ``(height, width)`` beside them so that a caller can put a cell back where it was.
        """
        features = self.body(values)["0"]
        projected = self.project(features)
        return EncoderOutput(
            _flatten(projected).permute(1, 0, 2),
            _flatten(_position_embedding(projected)).permute(1, 0, 2),
            (int(projected.shape[-2]), int(projected.shape[-1])),
        )

    def freeze(self) -> None:
        """Keeps the ResNet's weights fixed and leaves the 1x1 projection trainable."""
        self.body.requires_grad_(False)


class TimmEncoder(EncoderBlock):
    """Any ``timm`` model as an encoder: pretrained or random, and either a feature map or a token sequence.

    ``timm.create_model(name, pretrained=..., num_classes=0, in_chans=...)`` and ``forward_features`` is the whole of it.
    Two things about it are worth stating because they are what makes it work on frames that are not 224x224 ImageNet
    photographs:

    * **The model's own input size and statistics are read off the model** (``timm.data.resolve_model_data_config``) and
      declared here, so :meth:`prepare` resizes to the size the weights expect and normalises by the statistics they were
      fitted to. Measured: ``timm``'s ``resnet18`` declares ImageNet's ``(0.485, 0.456, 0.406)``/``(0.229, 0.224,
      0.225)`` and ``vit_tiny_patch16_224`` declares ``0.5``/``0.5`` for both — the second normalised with the first's
      numbers is an input no pretrained weight has ever seen.
    * **A token sequence is not a grid.** ``forward_features`` returns ``(batch, channels, height, width)`` for a
      convolutional model and ``(batch, tokens, features)`` for a transformer; the first is flattened into cells with the
      sine position embedding, the second is read as tokens with **no** positional embedding of ours, because the model
      added its own. ``num_prefix_tokens`` (the class token, and any register tokens) are dropped: they are not sensor
      cells, and the memory's layout is what the attention split is read against.

    The output kind and the feature width are settled by a **probe forward at build time**, not by a table of model names:
    a table would be wrong for the next model in timm's catalogue. The probe runs in evaluation mode and under
    ``no_grad`` — a batch norm in training mode would rewrite a pretrained model's running statistics with the zeros it
    was shown — and it is what turns "the projection was built for the wrong width" into a build error instead of a
    failure in the first training step.

    Args:
        config: The timm model's name, whether it starts pretrained, its channel count, whether to resize frames to the
            size it declares, and any extra ``timm.create_model`` keyword arguments.
        hidden_dim: Width of the tokens it emits [-].

    Raises:
        ValueError: If no model is named, or if what ``forward_features`` returns is neither a grid nor a token sequence
            this encoder can read.
    """

    def __init__(self, config: EncoderCfg, hidden_dim: int) -> None:
        super().__init__()
        timm = _timm()
        name = str(config.model)
        if not name:
            raise ValueError(
                f"the timm encoder is named by its model, e.g. model='vit_tiny_patch16_224' or model='convnext_tiny'; "
                f"its catalogue is timm's, and the encoder for {config.source!r} names none"
            )
        try:
            model = timm.create_model(
                name,
                pretrained=bool(config.pretrained),
                num_classes=0,
                in_chans=int(config.in_chans),
                **config.option_map(),
            )
        except (TypeError, RuntimeError, ValueError) as exc:
            # timm reports an unknown model, a model with no pretrained weights of that name, and an unknown keyword
            # argument as three different exception types, and none of them says which *encoder* was being built.
            raise ValueError(
                f"timm.create_model({name!r}, pretrained={bool(config.pretrained)}, in_chans={config.in_chans}, "
                f"options={config.option_map()!r}) failed: {exc}; the encoder for {config.source!r} names it"
            ) from exc
        data = timm.data.resolve_model_data_config(model)
        height, width = (int(size) for size in data["input_size"][-2:])
        mean = tuple(float(value) for value in data["mean"])
        std = tuple(float(value) for value in data["std"])
        if len(mean) != int(config.in_chans) or len(std) != int(config.in_chans):
            raise ValueError(
                f"{name!r} declares {len(mean)} input statistics and this encoder reads {config.in_chans} channel(s); "
                f"a sensor whose statistics the model does not declare needs its own block, reachable by "
                f"'module.path:Attribute' (policy/encoders.py)"
            )
        self.body = model
        self.channels = int(config.in_chans)
        self.output_dim = int(hidden_dim)
        self.mean = mean
        self.std = std
        self.input_size = (height, width) if config.resize else None
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                probe = model.forward_features(torch.zeros(1, int(config.in_chans), height, width))
        finally:
            model.train(was_training)
        if probe.dim() == 4:
            self.project: nn.Module = nn.Conv2d(int(probe.shape[1]), int(hidden_dim), kernel_size=1)
            self.prefix_tokens = 0
        elif probe.dim() == 3:
            prefix = int(getattr(model, "num_prefix_tokens", 0))
            if int(probe.shape[1]) <= prefix:
                raise ValueError(
                    f"{name!r} returned {int(probe.shape[1])} tokens of which {prefix} are prefix tokens, so it has no "
                    f"sensor cells left to read"
                )
            self.project = nn.Linear(int(probe.shape[-1]), int(hidden_dim))
            self.prefix_tokens = prefix
        else:
            raise ValueError(
                f"{name!r} returned a {probe.dim()}-dimensional tensor from forward_features "
                f"{tuple(probe.shape)}; this encoder reads a feature map (batch, channels, height, width) or a token "
                f"sequence (batch, tokens, features), and a model of another shape needs its own block "
                f"(policy/encoders.py)"
            )
        self.grid = bool(probe.dim() == 4)

    def forward(self, values: torch.Tensor) -> EncoderOutput:
        """Returns the model's features as tokens, with the positional embedding it is entitled to.

        Args:
            values: ``(batch, channels, height, width)``, as :meth:`prepare` returns them.

        Returns:
            ``(batch, tokens, hidden)`` and, for a convolutional model, the sine position embedding of the same shape;
            ``None`` for a transformer, whose features already carry its own. A convolutional model also states the
            feature map's ``(height, width)``; a transformer states none, because its tokens are a sequence whose order
            is the model's own and not a grid this repository laid out (`EncoderOutput.grid`).
        """
        features = self.body.forward_features(values)
        if not self.grid:
            return EncoderOutput(self.project(features[:, self.prefix_tokens :]), None)
        projected = self.project(features)
        return EncoderOutput(
            _flatten(projected).permute(1, 0, 2),
            _flatten(_position_embedding(projected)).permute(1, 0, 2),
            (int(projected.shape[-2]), int(projected.shape[-1])),
        )

    def freeze(self) -> None:
        """Keeps the model's weights fixed and leaves the projection into the transformer trainable."""
        self.body.requires_grad_(False)


class PointNetEncoder(EncoderBlock):
    """DP3-style PointNet encoder for 3D point clouds `(B, N, C)` (XYZ / XYZRGB) or organized `(B, C, H, W)` maps.

    Emits `num_tokens` (default 4) geometric tokens of width `hidden_dim` via per-point LayerNorm+MLP +
    multi-scale global max/mean/attention pooling so transformer policies attend directly to 3D structure.
    """

    def __init__(self, config: EncoderCfg, hidden_dim: int) -> None:
        super().__init__()
        in_chans = int(config.in_chans)
        opts = config.option_map()
        num_tokens = int(opts.get("num_tokens", 4))
        self.channels = in_chans
        self.output_dim = int(hidden_dim)
        self.mean = (0.0,) * in_chans
        self.std = (1.0,) * in_chans
        self.input_size = None
        self.num_tokens = max(1, num_tokens)

        self.mlp = nn.Sequential(
            nn.Linear(in_chans, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        if config.pretrained and in_chans >= 6:
            sd = _cached_torchvision_resnet_sd("resnet18")
            with torch.no_grad():
                # Transfer pretrained ResNet-18 center RGB appearance filters onto XYZRGB columns [3:6]
                w_rgb = sd["conv1.weight"][:, :, 3, 3]  # (64, 3)
                self.mlp[0].weight[:, 3:6].copy_(w_rgb)
            self.pretrained_source = "torchvision:ResNet18_Weights_rgb_point_transfer"
        else:
            self.pretrained_source = "scratch"
        self.attn_logits = nn.Linear(256, self.num_tokens)
        self.project = nn.Linear(512, int(hidden_dim))

    def prepare(self, frames: torch.Tensor, *, device: str | torch.device | None = None) -> torch.Tensor:
        target_dev = device if device is not None else next(self.parameters()).device
        x = frames.to(device=target_dev, dtype=torch.float32)
        if x.ndim == 4 and x.shape[-1] == self.channels:
            # Organized (B, H, W, C) -> (B, H*W, C)
            x = x.reshape(x.shape[0], -1, self.channels)
        elif x.ndim == 4 and x.shape[1] == self.channels:
            x = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1, self.channels)
        if x.ndim != 3 or x.shape[-1] != self.channels:
            raise ValueError(f"PointNetEncoder expects (B, N, {self.channels}) or (B, H, W, {self.channels}), got {tuple(x.shape)}")
        return x

    def forward(self, values: torch.Tensor) -> EncoderOutput:
        if values.ndim == 4:
            if values.shape[-1] == self.channels:
                values = values.reshape(values.shape[0], -1, self.channels)
            else:
                values = values.permute(0, 2, 3, 1).reshape(values.shape[0], -1, values.shape[1])
        pts = self.mlp(values)  # (B, N, 256)
        logits = self.attn_logits(pts)  # (B, N, K)
        if self.channels == 4:
            # Organized metric pointcloud `[x, y, z, valid]`: strictly mask invalid (valid <= 0.5) pixels!
            valid = values[..., 3] > 0.5  # (B, N)
            has_any = valid.any(dim=1, keepdim=True)  # (B, 1)
            safe_valid = torch.where(has_any, valid, torch.ones_like(valid))
            pts_max_in = pts.masked_fill(~safe_valid.unsqueeze(-1), -1e9)
            global_max = pts_max_in.max(dim=1, keepdim=True).values
            global_max = torch.where(has_any.unsqueeze(-1), global_max, torch.zeros_like(global_max))
            global_max = global_max.expand(-1, self.num_tokens, -1)
            logits = logits.masked_fill(~safe_valid.unsqueeze(-1), -1e9)
            weights = torch.softmax(logits, dim=1)
            weights = torch.where(has_any.unsqueeze(-1), weights, torch.zeros_like(weights))
        else:
            global_max = pts.max(dim=1, keepdim=True).values.expand(-1, self.num_tokens, -1)
            weights = torch.softmax(logits, dim=1)  # (B, N, K)
        pooled = torch.einsum("bnk,bnd->bkd", weights, pts)   # (B, K, 256)
        tokens = self.project(torch.cat([pooled, global_max], dim=-1))  # (B, K, hidden_dim)
        return EncoderOutput(tokens, None, None)

    def freeze(self) -> None:
        self.mlp.requires_grad_(False)


class Voxel3DEncoder(EncoderBlock):
    """3D Volumetric ConvNet encoder for dense 3D voxel grids `(B, C, Vx, Vy, Vz)` (occupancy + RGB)."""

    def __init__(self, config: EncoderCfg, hidden_dim: int) -> None:
        super().__init__()
        in_chans = int(config.in_chans)
        opts = config.option_map()
        pool_grid = int(opts.get("pool_grid", 2))
        self.channels = in_chans
        self.output_dim = int(hidden_dim)
        self.mean = (0.0,) * in_chans
        self.std = (1.0,) * in_chans
        self.input_size = None
        self.pool_grid = max(1, pool_grid)

        self.body = nn.Sequential(
            nn.Conv3d(in_chans, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.AdaptiveAvgPool3d((self.pool_grid, self.pool_grid, self.pool_grid)),
        )
        self.project = nn.Linear(128, int(hidden_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, self.pool_grid ** 3, int(hidden_dim)) * 0.02)

    def prepare(self, frames: torch.Tensor, *, device: str | torch.device | None = None) -> torch.Tensor:
        target_dev = device if device is not None else next(self.parameters()).device
        x = frames.to(device=target_dev, dtype=torch.float32)
        if x.ndim == 5 and x.shape[-1] == self.channels and x.shape[1] != self.channels:
            x = x.permute(0, 4, 1, 2, 3).contiguous()
        if x.ndim != 5 or x.shape[1] != self.channels:
            raise ValueError(f"Voxel3DEncoder expects (B, {self.channels}, Vx, Vy, Vz) or channel-last, got {tuple(x.shape)}")
        return x

    def forward(self, values: torch.Tensor) -> EncoderOutput:
        feats = self.body(values)  # (B, 128, G, G, G)
        b = feats.shape[0]
        tokens = self.project(feats.reshape(b, 128, -1).transpose(1, 2))
        pos = self.pos_embed.expand(b, -1, -1).to(dtype=tokens.dtype)
        return EncoderOutput(tokens, pos, None)

    def freeze(self) -> None:
        self.body.requires_grad_(False)


class TactileEncoder(EncoderBlock):
    """High-resolution optical tactile CNN encoder preserving native aspect ratio (GelSight Mini & portrait XenseWS)."""

    def __init__(self, config: EncoderCfg, hidden_dim: int) -> None:
        super().__init__()
        in_chans = int(config.in_chans)
        opts = config.option_map()
        is_depth = in_chans == 1 or str(config.group) == "tactile_depth"
        self.channels = in_chans
        self.output_dim = int(hidden_dim)
        if is_depth:
            # Indentation depth arrives in meters (~0..3 mm); scale onto ~[0, 1] instead of ImageNet [0.5, 0.25].
            depth_scale_m = float(opts.get("depth_scale_m", 0.003))
            self.mean = (0.0,) * in_chans
            self.std = (max(depth_scale_m, 1e-6),) * in_chans
        else:
            self.mean = (0.5,) * in_chans
            self.std = (0.25,) * in_chans
        # Fully convolutional: keep native aspect ratio (e.g. 210x120 portrait XenseWS or 120x160 GelSight)
        # unless `options={"resize_hw": "H,W"}` is explicitly requested.
        resize_hw = opts.get("resize_hw")
        if resize_hw is not None:
            if isinstance(resize_hw, str):
                h_str, w_str = resize_hw.split(",")
                self.input_size: tuple[int, int] | None = (int(h_str), int(w_str))
            else:
                self.input_size = (int(resize_hw[0]), int(resize_hw[1]))
        else:
            self.input_size = None

        self.body = _build_resnet18_stage2_body(
            in_chans,
            pretrained=bool(config.pretrained),
            first_stride=(2, 2),
            channel_mode="repeat",
        )
        self.pretrained_source = (
            "torchvision:ResNet18_Weights_tactile_stage2" if config.pretrained else "scratch"
        )
        self.project = nn.Conv2d(128, int(hidden_dim), kernel_size=1)

    def forward(self, values: torch.Tensor) -> EncoderOutput:
        feats = self.body(values)
        proj = self.project(feats)
        return EncoderOutput(
            _flatten(proj).permute(1, 0, 2),
            _flatten(_position_embedding(proj)).permute(1, 0, 2),
            (int(proj.shape[-2]), int(proj.shape[-1])),
        )

    def freeze(self) -> None:
        self.body.requires_grad_(False)


class DepthEncoder(EncoderBlock):
    """Metric depth CNN encoder for 2-channel `[depth_m, valid]` (or 1-channel `depth_m`) camera maps.

    Strictly zeroes invalid pixels (`valid <= 0.5`) before normalization and convolution so NaN/sentinel
    holes never leak into policy representations (`0.00e+00` leak).
    """

    def __init__(self, config: EncoderCfg, hidden_dim: int) -> None:
        super().__init__()
        in_chans = int(config.in_chans)
        if in_chans not in (1, 2):
            raise ValueError(f"DepthEncoder expects in_chans=1 or 2 ([depth_m, valid]), got {in_chans}")
        opts = config.option_map()
        self.channels = in_chans
        self.output_dim = int(hidden_dim)
        self.depth_center_m = float(opts.get("depth_center_m", 0.5))
        self.depth_scale_m = max(float(opts.get("depth_scale_m", 1.0)), 1e-4)
        self.mean = (0.0,) * in_chans
        self.std = (1.0,) * in_chans
        self.input_size = None

        self.body = _build_resnet18_stage2_body(
            in_chans,
            pretrained=bool(config.pretrained),
            first_stride=(2, 2),
            channel_mode="repeat",
        )
        self.pretrained_source = (
            "torchvision:ResNet18_Weights_depth_stage2" if config.pretrained else "scratch"
        )
        self.project = nn.Conv2d(128, int(hidden_dim), kernel_size=1)

    def prepare(self, frames: torch.Tensor, *, device: str | torch.device | None = None) -> torch.Tensor:
        target_dev = device if device is not None else next(self.parameters()).device
        x = frames.to(device=target_dev, dtype=torch.float32)
        if x.ndim == 4 and x.shape[-1] == self.channels and x.shape[1] != self.channels:
            x = x.permute(0, 3, 1, 2).contiguous()
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"DepthEncoder expects (B, H, W, {self.channels}) or (B, {self.channels}, H, W), got {tuple(x.shape)}")
        if self.channels == 2:
            valid = (x[:, 1:2] > 0.5).to(dtype=torch.float32)
            depth_raw = torch.where(valid > 0.5, torch.nan_to_num(x[:, 0:1], nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(x[:, 0:1]))
            depth_norm = ((depth_raw - self.depth_center_m) / self.depth_scale_m) * valid
            return torch.cat([depth_norm, valid], dim=1)
        depth_raw = torch.nan_to_num(x[:, 0:1], nan=0.0, posinf=0.0, neginf=0.0)
        valid = (depth_raw > 0.0).to(dtype=torch.float32)
        return ((depth_raw - self.depth_center_m) / self.depth_scale_m) * valid

    def forward(self, values: torch.Tensor) -> EncoderOutput:
        feats = self.body(values)
        proj = self.project(feats)
        return EncoderOutput(
            _flatten(proj).permute(1, 0, 2),
            _flatten(_position_embedding(proj)).permute(1, 0, 2),
            (int(proj.shape[-2]), int(proj.shape[-1])),
        )

    def freeze(self) -> None:
        self.body.requires_grad_(False)


class AudioMelEncoder(EncoderBlock):
    """2D Log-Mel spectrogram CNN encoder for causal contact audio & WorldSonus 48 kHz acoustics."""

    def __init__(self, config: EncoderCfg, hidden_dim: int) -> None:
        super().__init__()
        in_chans = int(config.in_chans)
        self.channels = in_chans
        self.output_dim = int(hidden_dim)
        self.mean = (-4.0,) * in_chans
        self.std = (4.0,) * in_chans
        self.input_size = None

        self.body = _build_resnet18_stage2_body(
            in_chans,
            pretrained=bool(config.pretrained),
            first_stride=(2, 1),
            channel_mode="sum",
            pool=nn.AdaptiveAvgPool2d((2, 4)),
        )
        self.pretrained_source = (
            "torchvision:ResNet18_Weights_mel_channel_summed" if config.pretrained else "scratch"
        )
        self.project = nn.Conv2d(128, int(hidden_dim), kernel_size=1)

    def prepare(self, frames: torch.Tensor, *, device: str | torch.device | None = None) -> torch.Tensor:
        target_dev = device if device is not None else next(self.parameters()).device
        x = frames.to(device=target_dev, dtype=torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.ndim == 4 and x.shape[-1] == self.channels and x.shape[1] != self.channels:
            x = x.permute(0, 3, 1, 2).contiguous()
        mean = torch.tensor(self.mean, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
        std = torch.tensor(self.std, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
        return (x - mean) / std

    def forward(self, values: torch.Tensor) -> EncoderOutput:
        feats = self.body(values)
        proj = self.project(feats)
        return EncoderOutput(
            _flatten(proj).permute(1, 0, 2),
            _flatten(_position_embedding(proj)).permute(1, 0, 2),
            (int(proj.shape[-2]), int(proj.shape[-1])),
        )

    def freeze(self) -> None:
        self.body.requires_grad_(False)


ENCODERS: dict[str, EncoderBuilder] = {
    "resnet": ResNetEncoder,
    "timm": TimmEncoder,
    "depth_cnn": DepthEncoder,
    "pointnet": PointNetEncoder,
    "voxel3d": Voxel3DEncoder,
    "tactile_cnn": TactileEncoder,
    "audio_mel": AudioMelEncoder,
}
"""Name to builder, for the blocks that ship [-]. :func:`register_encoder` adds a user's own."""

