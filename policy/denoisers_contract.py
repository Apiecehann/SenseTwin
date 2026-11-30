"""The denoiser contract: what a block is handed, and what it hands back.

`Denoiser` is the whole of what a user's own block has to satisfy — the two facts it declares and the one method it
implements — and it is what both blocks that ship and one written in another package subclass. It is separate from the
blocks themselves because a block imports this one and nothing else of the tier.
"""

from __future__ import annotations

import torch
from torch import nn


class Denoiser(nn.Module):
    """One denoiser: a noisy chunk and a condition vector in, the noise that was mixed in out.

    Subclassing this is the whole contract for a user's own denoiser: set ``width`` and ``depth`` in ``__init__`` and
    implement :meth:`forward`. The model builds the condition and runs the sampler; a block never sees a timestep, a
    schedule or an encoder, which is what keeps two denoisers from being two models.

    Attributes:
        width: The width the block computes in [-]; the model projects a sensed input into it.
        depth: How many stages the block mixes through [-].
    """

    width: int = 0
    depth: int = 0

    def forward(self, sample: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Returns the noise the block predicts was mixed into ``sample``.

        Args:
            sample: ``(batch, action_dim, chunk_size)`` — the noisy chunk, the action axis *first*, because both blocks
                mix along the horizon.
            condition: ``(batch, condition_dim)``, as :meth:`policy.diffusion.DiffusionNet.condition` builds it.

        Returns:
            ``(batch, action_dim, chunk_size)``, in the units ``sample`` is in.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement forward")
