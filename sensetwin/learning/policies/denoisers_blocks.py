"""The blocks that ship, and the table of their names.

`UNetDenoiser` is the published Diffusion Policy network and the default, and `ViTDenoiser` is a transformer over the
same horizon; `_ConvBlock`, `_Downsample`, `_Upsample` and `_ViTBlock` are what the two are built from, and `DENOISERS`
is the names a configuration may use.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from sensetwin.learning.policies.denoisers_contract import Denoiser

if TYPE_CHECKING:
    from sensetwin.learning.policies.denoisers_config import DenoiserCfg
    from sensetwin.learning.policies.denoisers_registry import DenoiserBuilder


# ---------------------------------------------------------------------------- the two that ship


class _ConvBlock(nn.Module):
    """One convolution block: Conv1d, group norm, Mish, then FiLM from the condition.

    The published block. What the condition is mixed in by is a per-channel scale and shift the block *predicts* from
    it, rather than an extra input channel or an added vector, which is what lets one denoiser answer a different chunk
    for every observation in a batch.

    Args:
        in_channels: Channels read [-].
        out_channels: Channels written [-].
        kernel_size: Convolution window [-]; odd.
        n_groups: Groups per group normalisation [-].
        condition_dim: Width of the vector the FiLM layer reads [-].
    """

    def __init__(
        self, in_channels: int, out_channels: int, *, kernel_size: int, n_groups: int, condition_dim: int
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.norm = nn.GroupNorm(n_groups, out_channels)
        self.film = nn.Linear(condition_dim, out_channels * 2)

    def forward(self, features: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Returns ``(batch, out_channels, steps)``."""
        hidden = F.mish(self.norm(self.conv(features)))
        scale, shift = self.film(condition).chunk(2, dim=-1)
        return scale.unsqueeze(-1) * hidden + shift.unsqueeze(-1)


class _Downsample(nn.Module):
    """Halves the horizon: a strided convolution, so the reduction is learned rather than pooled."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, stride=2, padding=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Returns the same signal at half the length."""
        return self.conv(features)


class _Upsample(nn.Module):
    """Doubles the horizon: the arithmetic inverse of :class:`_Downsample`, so the skips line up."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose1d(channels, channels, 4, stride=2, padding=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Returns the same signal at twice the length."""
        return self.conv(features)


class UNetDenoiser(Denoiser):
    """The published denoiser: a one-dimensional convolutional U-Net over the horizon.

    The chunk is a ``(batch, action_dim, chunk_size)`` signal, each level's two blocks mix it along the horizon, the
    horizon halves between levels and doubles back through the skip connections, and every block is conditioned on the
    condition vector by FiLM.

    Args:
        config: The width, the depth, the window and the normalisation groups.
        action_dim: Action channels the chunk has [-].
        chunk_size: Horizon the network convolves over [-].
        condition_dim: Width of the vector every block is conditioned on [-].

    Raises:
        ValueError: If the configuration states an option, an even window, a horizon that does not halve into whole steps
            at this depth, or level widths that do not divide into the groups — each naming the two numbers it relates.
    """

    def __init__(self, config: DenoiserCfg, action_dim: int, chunk_size: int, condition_dim: int) -> None:
        super().__init__()
        if config.options:
            raise ValueError(
                f"the unet denoiser reads no options and was given {dict(config.options)}; a block with constructor "
                f"arguments of its own is named by 'module.path:Attribute' (policy/denoisers.py)"
            )
        kernel_size = int(config.kernel_size)
        if kernel_size % 2 == 0:
            raise ValueError(
                f"a convolution window is odd so that it keeps the length it was given; got kernel_size {kernel_size}"
            )
        levels = int(config.depth)
        halvings = 2 ** (levels - 1)
        if int(chunk_size) % halvings:
            # A level's pre-downsample output is concatenated with the upsampled tensor coming back, so the two are the
            # same length by construction: a horizon that does not halve exactly is a shape error in the middle of the
            # network rather than a shorter chunk.
            raise ValueError(
                f"a chunk of {int(chunk_size)} steps does not halve {levels - 1} time(s) into whole steps; the network's "
                f"skips are the halves of one horizon, so chunk_size is a multiple of {halvings}"
            )
        widths = config.level_widths()
        for width in widths:
            if width % int(config.n_groups):
                raise ValueError(
                    f"the level widths {list(widths)} do not divide into {int(config.n_groups)} group(s); a group "
                    f"normalisation needs every channel to belong to one group"
                )
        block = {"kernel_size": kernel_size, "n_groups": int(config.n_groups), "condition_dim": int(condition_dim)}
        self.down = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for index, width in enumerate(widths):
            in_channels = int(action_dim) if index == 0 else widths[index - 1]
            self.down.append(
                nn.ModuleList([_ConvBlock(in_channels, width, **block), _ConvBlock(width, width, **block)])
            )
            if index < len(widths) - 1:
                self.downsamples.append(_Downsample(width))
        self.mid = nn.ModuleList(
            [_ConvBlock(widths[-1], widths[-1], **block), _ConvBlock(widths[-1], widths[-1], **block)]
        )
        self.up = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for index in reversed(range(len(widths))):
            out_width = widths[index - 1] if index > 0 else widths[0]
            # The skip doubles the channels at every level: `widths[index]` coming up from the level below or out of the
            # mid block, and `widths[index]` from the level's own pre-downsample output.
            self.up.append(
                nn.ModuleList(
                    [_ConvBlock(widths[index] * 2, out_width, **block), _ConvBlock(out_width, out_width, **block)]
                )
            )
            if index > 0:
                self.upsamples.append(_Upsample(out_width))
        self.final = nn.Conv1d(widths[0], int(action_dim), 1)
        self.width = int(config.width)
        self.depth = levels

    def forward(self, sample: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Returns ``(batch, action_dim, chunk_size)``: the noise the U-Net predicts."""
        hidden = sample
        skips: list[torch.Tensor] = []
        for index, blocks in enumerate(self.down):
            for module in blocks:
                hidden = module(hidden, condition)
            skips.append(hidden)
            if index < len(self.downsamples):
                hidden = self.downsamples[index](hidden)
        for module in self.mid:
            hidden = module(hidden, condition)
        for position, index in enumerate(reversed(range(len(self.down)))):
            hidden = torch.cat([hidden, skips[index]], dim=1)
            for module in self.up[position]:
                hidden = module(hidden, condition)
            if index > 0:
                # Every level but the shallowest hands its output back up: the position-th entry is that level's own
                # upsample, because both lists were built in the same descending order.
                hidden = self.upsamples[position](hidden)
        return self.final(hidden)


class _ViTBlock(nn.Module):
    """One transformer block over the horizon: normalise into a self-attention, then a feed-forward.

    The conditioning is the U-Net block's, deliberately: a per-channel scale and shift predicted from the condition
    vector, applied to the normalised tokens before the attention reads them. So the two denoisers differ in who may look
    at whom — a convolution's window against the whole horizon — and in nothing about how the observation arrives.

    Args:
        width: Token width [-].
        heads: Attention heads [-]; the width divides by it.
        condition_dim: Width of the vector the FiLM layer reads [-].
        mlp_ratio: Feed-forward width as a multiple of the token width [-].
    """

    def __init__(self, width: int, *, heads: int, condition_dim: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.film = nn.Linear(condition_dim, width * 2)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * int(mlp_ratio)), nn.GELU(), nn.Linear(width * int(mlp_ratio), width)
        )

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Returns ``(batch, steps, width)``."""
        scale, shift = self.film(condition).chunk(2, dim=-1)
        conditioned = self.norm(tokens) * scale.unsqueeze(1) + shift.unsqueeze(1)
        attended, _ = self.attn(conditioned, conditioned, conditioned, need_weights=False)
        hidden = tokens + attended
        return hidden + self.mlp(self.mlp_norm(hidden))


class ViTDenoiser(Denoiser):
    """The second: a transformer over the horizon, one token per horizon step.

    The chunk is ``(batch, action_dim, chunk_size)``, so a step is a token of ``action_dim`` channels; each is projected
    to the block's width, a **learned** position table says which step it is (the horizon is fixed at build time, so a
    table is exact, and a transformer's own position is a learned one rather than the sine ladder a convolution needs),
    and every block attends over all of them at once. The head that answers is linear, so the block's answer is the
    chunk's shape and units.

    Args:
        config: The token width, the number of blocks and the attention heads.
        action_dim: Action channels a token carries [-].
        chunk_size: Horizon, which is also the number of tokens [-].
        condition_dim: Width of the vector every block is conditioned on [-].

    Raises:
        ValueError: If the configuration states an option, or a width that does not divide into its heads — each naming
            the two numbers it relates.
    """

    def __init__(self, config: DenoiserCfg, action_dim: int, chunk_size: int, condition_dim: int) -> None:
        super().__init__()
        if config.options:
            raise ValueError(
                f"the vit denoiser reads no options and was given {dict(config.options)}; a block with constructor "
                f"arguments of its own is named by 'module.path:Attribute' (policy/denoisers.py)"
            )
        width, depth, heads = int(config.width), int(config.depth), int(config.heads)
        if width % heads:
            raise ValueError(
                f"the transformer denoiser's width {width} does not divide into {heads} head(s); each head needs a whole "
                f"width"
            )
        self.patch = nn.Linear(int(action_dim), width)
        self.position = nn.Parameter(torch.zeros(1, int(chunk_size), width))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(
            [_ViTBlock(width, heads=heads, condition_dim=int(condition_dim)) for _ in range(depth)]
        )
        self.answer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, int(action_dim)))
        self.width = width
        self.depth = depth
        self.action_dim = int(action_dim)
        self.chunk_size = int(chunk_size)

    def forward(self, sample: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Returns ``(batch, action_dim, chunk_size)``: the noise the transformer predicts."""
        tokens = self.patch(sample.transpose(1, 2)) + self.position
        for block in self.blocks:
            tokens = block(tokens, condition)
        return self.answer(tokens).transpose(1, 2)


DENOISERS: dict[str, DenoiserBuilder] = {"unet": UNetDenoiser, "vit": ViTDenoiser}
"""Name to builder, for the blocks that ship [-]. :func:`register_denoiser` adds a user's own."""
