"""The denoiser tier: how a diffusion model mixes the action horizon.

A diffusion model's network answers one question — what noise was mixed into this chunk — and the answer has the chunk's
own shape. Everything else about the call is the **model's**: the noise schedule, the corruption, the ladder of steps, and
the condition vector, which is built once per call out of the step, the observation row and one vector per sensed input
(:meth:`policy.diffusion.DiffusionNet.condition`). What is left to a denoiser is how the horizon is mixed, and that is
this tier. The contract is two statements:

* ``forward(sample, condition)`` reads a ``(batch, action_dim, chunk_size)`` noisy chunk and the ``(batch,
  condition_dim)`` condition, and answers the noise in the chunk's own shape and units.
* the block declares ``width`` — the width it computes in, which is also the width a sensed input is projected to, because
  the condition is what every block is conditioned on — and ``depth``, how many stages it mixes through.

**A denoiser is a variation and not a second model**, and that is what the contract above buys: the schedule, the ladder,
the seed a sample starts from, the observation's own embedding and the encoder each sensed input is read through are the
model's and are identical whichever block is named. Two runs that name two denoisers differ in the mixing and in nothing
else, which is the whole of what makes a comparison between them a comparison of that. Two blocks ship:

* **``unet``** — a one-dimensional convolutional U-Net over the horizon. The chunk is a signal of ``action_dim`` channels,
  each level's two blocks mix it along the horizon, the horizon halves between levels and doubles back through the skip
  connections, and every block is conditioned by FiLM. This is the published Diffusion Policy network, and it is the
  default.
* **``vit``** — a transformer over the horizon. One token per horizon step, a learned position table, one self-attention
  over all of them per block, and the *same* FiLM conditioning the U-Net's blocks use, so what the two do differently is
  who is allowed to look at whom: a convolution sees a window, an attention sees the whole horizon.

**The published transformer variant is not copied, and the two reasons are worth stating.** It conditions by
cross-attention onto the observation encoder's own per-cell *tokens* — which would make the observation reach one denoiser
through a different mechanism than the other, and so make the encoder a run states part of the difference a comparison is
supposed to isolate — and it is eight layers deep against the U-Net's three levels. Here the observation arrives as the one
pooled condition vector the model builds, whichever block is named, and the two blocks are built at the same width and
depth by default and the same noise schedule runs either. So a run that swaps ``--denoiser`` varies one thing. A run that
wants a deeper transformer states ``depth`` in the configuration, which is how the U-Net's ``kernel_size`` and
``n_groups`` are stated already.

Naming one is the encoder tier's mechanism at a second place: a registered name (:func:`denoiser_names`),
``module.path:Attribute`` for a user's own block, or :func:`register_denoiser` under a name of your own. A user's block
subclasses :class:`Denoiser`, declares its width and depth, and is handed its own configuration, so a second architecture
is an entry and not a branch (`docs/09-policy` §11c).

The tier is one file per subject — :mod:`policy.denoisers_contract` for the block contract,
:mod:`policy.denoisers_config` for the configuration that states a shape, :mod:`policy.denoisers_blocks` for the blocks
that ship with the table of their names, and :mod:`policy.denoisers_registry` for naming one — and this module
re-exports all of it, so every name a caller imported from ``policy.denoisers`` is still importable from it.
"""

from __future__ import annotations

__all__ = [
    "DENOISERS",
    "Denoiser",
    "DenoiserCfg",
    "UNetDenoiser",
    "ViTDenoiser",
    "build_denoiser",
    "denoiser_names",
    "register_denoiser",
    "resolve_denoiser",
]

from sensetwin.learning.policies.denoisers_blocks import _ConvBlock, _Downsample, _Upsample, _ViTBlock, DENOISERS, UNetDenoiser, ViTDenoiser
from sensetwin.learning.policies.denoisers_config import DenoiserCfg
from sensetwin.learning.policies.denoisers_contract import Denoiser
from sensetwin.learning.policies.denoisers_registry import DenoiserBuilder, build_denoiser, denoiser_names, register_denoiser, resolve_denoiser
