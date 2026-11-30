"""The encoder contract: what a block is handed, and what it hands back.

`EncoderBlock` is the whole of what a user's own encoder has to satisfy — the four facts it declares and the one
conversion from the renderer's bytes to a tensor it inherits — and `EncoderOutput` is what its `forward` returns: the
tokens, the positional embedding to add to them, and the grid they are the row-major flattening of. It is separate from
the blocks that ship and from the tier that names them because a block written in another package subclasses this one
and imports nothing else of the tier.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from sensetwin.learning.policies.images import image_tensor


class EncoderOutput(NamedTuple):
    """What a block emits: the tokens, the positional embedding to add to them, and the grid they sat on.

    Attributes:
        features: ``(batch, tokens, output_dim)``.
        pos: ``(batch, tokens, output_dim)`` to be added to the features' keys, or ``None`` when the block's own model
            already put position into them (a transformer with a learned position embedding).
        grid: ``(height, width)`` of the feature map the tokens are the row-major flattening of, or ``None`` when the
            block's tokens are not a grid at all (a transformer's fixed patch sequence, whose tokens *are* the picture's
            patches and whose order is the model's own). ``None`` is a statement and not a gap: a caller that reshapes
            tokens into a picture has to be handed the shape, because a token count factors several ways and a picture
            put on the wrong grid is a wrong picture rather than a missing one (``policy.attribution``).
    """

    features: torch.Tensor
    pos: torch.Tensor | None = None
    grid: tuple[int, int] | None = None


class EncoderBlock(nn.Module):
    """One sensor's encoder: frames in, tokens out, and the four facts it has to declare.

    Subclassing this is the whole contract for a user's own encoder: set ``channels``, ``output_dim``, ``mean``, ``std``
    and ``input_size`` in ``__init__`` and implement :meth:`forward`. :meth:`prepare` is inherited and is the *one*
    conversion from the renderer's bytes to a tensor (:func:`policy.images.image_tensor`), so a user's block does not
    re-implement the scale, the resize or the normalisation and cannot get them differently wrong at training time and
    at run time.

    Attributes:
        channels: Channels of sensor data the block reads [-].
        output_dim: Width of the tokens it emits [-]; the transformer's ``hidden_dim``.
        mean: Per-channel mean its weights were fitted to [-].
        std: Per-channel standard deviation its weights were fitted to [-].
        input_size: ``(height, width)`` the weights expect, or ``None`` for a block that reads any size.
    """

    channels: int = 0
    output_dim: int = 0
    mean: tuple[float, ...] = ()
    std: tuple[float, ...] = ()
    input_size: tuple[int, int] | None = None

    def prepare(self, frames: torch.Tensor, *, device: str | torch.device | None = None) -> torch.Tensor:
        """Returns one camera's frames as the ``(batch, channels, height, width)`` tensor :meth:`forward` reads.

        Args:
            frames: ``(batch, height, width, channels)``, either ``uint8`` bytes (a dataset's videos) or a float tensor
                already in ``[0, 1]`` (an environment's observation row); the two producers need no flag.
            device: Where to put the result; ``None`` keeps the input's device.

        Returns:
            The scaled, resized and normalised tensor, channels first.

        Raises:
            ValueError: If the frames are not four-dimensional with the block's own channel count.
        """
        return image_tensor(frames, mean=self.mean, std=self.std, size=self.input_size, device=device)

    def forward(self, values: torch.Tensor) -> EncoderOutput:
        """Returns the tokens of one batch of prepared frames.

        Args:
            values: ``(batch, channels, height, width)``, as :meth:`prepare` returns them.

        Returns:
            The tokens and their positional embedding.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement forward")

    def freeze(self) -> None:
        """Freezes the block's pretrained body, leaving its projection into the transformer trainable.

        Raises:
            ValueError: If the block does not say how. A block whose weights are frozen wholesale would be a fixed
                random feature extractor when it was never pretrained, and a run that asked for ``frozen`` has to be told
                rather than given one.
        """
        raise ValueError(
            f"{type(self).__name__} does not say how to freeze its pretrained body; a block that supports "
            f"frozen=True overrides freeze() to keep the projection trainable (policy/encoders.py)"
        )
