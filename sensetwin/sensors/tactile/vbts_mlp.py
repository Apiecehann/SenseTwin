"""The colour network: Taccel's positional encoding, its two-stack MLP, and what it is read with.

The half of :mod:`sensetwin.sensors.vbts` that turns a normal into a colour, and the only half that carries
trained weights: :func:`pixel_encoding` is the paper's encoding, :class:`VbtsMlp` is the architecture
``n2rgb.pth`` loads into, :func:`load_mlp` reads a checkpoint's own shape off it, and :func:`read_reference` is
the rest-state photograph the network's answer is a residual against. Nothing here casts a ray or touches warp.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch


def pixel_encoding(coordinates: torch.Tensor, height: int, width: int, n_pe: int) -> torch.Tensor:
    """Returns Taccel's positional encoding of a pixel's own index: ``(n, 2)`` in, ``(n, 2 * (n_pe + 1))`` out.

    The first term of each axis is the index itself and the rest are sines of the ``x`` index and cosines of the ``y``
    one, at ``2 ** i * pi`` over the image's size — the paper's encoding, with the two axes deliberately not the same
    function. Both denominators are the image's *own* height and width as Taccel's network defines them, which for the
    400 x 400 grid the shipped weights were trained at cannot be told apart; a non-square pad would need them re-fitted
    rather than reused.

    Args:
        coordinates: ``(n, 2)`` float32 pixel coordinates [-] — ``(x, y)``, columns then rows.
        height: The image's height [px], which scales the ``x`` axis.
        width: The image's width [px], which scales the ``y`` axis.
        n_pe: How many frequencies per axis [-].

    Returns:
        ``(n, 2 * (n_pe + 1))`` float32 [-].
    """
    x = coordinates[..., 0]
    y = coordinates[..., 1]
    encoded_x = torch.stack([x] + [torch.sin(x * 2**i * torch.pi / height) for i in range(n_pe)], dim=-1)
    encoded_y = torch.stack([y] + [torch.cos(y * 2**i * torch.pi / width) for i in range(n_pe)], dim=-1)
    return torch.cat([encoded_x, encoded_y], dim=-1)


class VbtsMlp(torch.nn.Module):
    """Taccel's colour network: two residual blocks over a normal and an encoded pixel, answering an RGB delta.

    The architecture is the trained one's, field for field, so ``n2rgb.pth`` loads with ``load_state_dict`` unchanged:
    a first stack of three linear layers, then a second that takes the *input concatenated with the first stack's
    output* — which is what makes ``fc2``'s first weight ``in_len + 256`` wide — and a three-channel answer clipped to
    ``[-1, 1]``.

    Attributes:
        fc1: The first stack, from the input to 256 features.
        fc2: The second stack, from the input and those features to three channels.
        input_depth: Whether the depth plane is part of the input, which changes the input's width by one.
        n_pe: Frequencies per axis in the positional encoding.
    """

    def __init__(self, in_len: int = 9, out_len: int = 3, n_pe: int = 2, input_depth: bool = False) -> None:
        """Builds the network.

        Args:
            in_len: Width of the input [-]: the normal, the encoding, and the depth when it is one of them.
            out_len: Width of the answer [-], three for a colour.
            n_pe: Frequencies per axis in the positional encoding.
            input_depth: Whether the depth plane is part of the input.
        """
        super().__init__()
        self.fc1 = torch.nn.Sequential(
            torch.nn.Linear(in_len, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 256),
            torch.nn.ReLU(),
        )
        self.fc2 = torch.nn.Sequential(
            torch.nn.Linear(in_len + 256, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, out_len),
        )
        self.input_depth = bool(input_depth)
        self.n_pe = int(n_pe)

    @property
    def in_len(self) -> int:
        """The input's width [-], read back off the first layer rather than remembered."""
        return int(self.fc1[0].weight.shape[1])

    def forward(self, normal: torch.Tensor, coordinates: torch.Tensor, depth: torch.Tensor | None = None) -> Any:
        """Returns the colour residual for every pixel [-, in ``[-1, 1]``].

        Args:
            normal: ``(n, 3)`` per-pixel normals from the depth plane [-].
            coordinates: ``(n, 2)`` per-pixel image coordinates [-].
            depth: ``(n,)`` or ``(n, 1)`` the depth plane [m], read only when the network takes one.

        Returns:
            ``(n, 3)`` the residual to add to the reference image [-].
        """
        parts = [normal, self.encoding(coordinates)]
        if self.input_depth:
            if depth is None:
                raise ValueError("this network takes the depth plane as one of its inputs and none was given")
            parts.insert(0, depth.reshape(normal.shape[0], -1))
        x = torch.cat(parts, dim=-1)
        features = self.fc1(x)
        return torch.clip(self.fc2(torch.cat([x, features], dim=-1)), -1.0, 1.0)

    def encoding(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Returns the positional encoding at the size this network was built for [-].

        The two denominators are the network's own image: Taccel's encoding divides the ``x`` index by the image's
        height and the ``y`` index by its width, and those two numbers are baked into the trained weights, so they are
        carried here rather than read off the grid a caller happens to be rendering. A renderer sets them from the grid
        it was built with (:meth:`VbtsRenderer.__init__`), which is where the two are known to be the same image.

        Args:
            coordinates: ``(n, 2)`` per-pixel image coordinates [-].

        Returns:
            ``(n, 2 * (n_pe + 1))`` float32 [-].
        """
        return pixel_encoding(coordinates, self.image_height, self.image_width, self.n_pe)

    image_height: int = 400
    """The image height the encoding divides the ``x`` index by [px], which is ``PadGrid.height`` for the shipped pad."""

    image_width: int = 400
    """The image width the encoding divides the ``y`` index by [px]."""


def load_mlp(path: str | Path, *, device: str = "cuda:0") -> VbtsMlp:
    """Loads the colour network from a checkpoint, reading its own shape off the weights.

    The input's width is not a parameter a caller passes: ``fc1``'s first weight is ``(256, in_len)``, and the network's
    positional encoding is two terms per axis plus the index itself, so ``in_len`` states ``n_pe`` and whether a depth
    plane is one of the inputs. A checkpoint whose widths do not agree with that is refused rather than built into
    something that would run and be wrong.

    Args:
        path: The checkpoint, as ``torch.save`` wrote a state dict or a whole module.
        device: The torch device the network is built on.

    Returns:
        The network, in evaluation mode and on the device.

    Raises:
        ValueError: If the weights are not a pair of stacks, or their widths do not state an encoding this module has.
    """
    stated = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(stated, torch.nn.Module):
        return stated.to(device).eval()
    shapes = {key: tuple(value.shape) for key, value in stated.items() if key.endswith(".weight")}
    for required in ("fc1.0.weight", "fc2.0.weight", "fc2.6.weight"):
        if required not in shapes:
            raise ValueError(
                f"{path} is not a colour network: it states {sorted(shapes)} and this architecture is two stacks named "
                f"`fc1` and `fc2`, whose first layers are `fc1.0.weight` and `fc2.0.weight`"
            )
    in_len = int(shapes["fc1.0.weight"][1])
    remainder = in_len - 3
    if remainder % 2 or remainder < 2:
        raise ValueError(
            f"{path} takes {in_len} inputs, and a network over a normal and an encoded pixel takes 3 plus an even "
            f"number of encoding terms; a depth plane would make it 4 plus them, which this module's own class states"
        )
    n_pe = remainder // 2 - 1
    if int(shapes["fc2.0.weight"][1]) != in_len + 256:
        raise ValueError(
            f"{path} takes {in_len} inputs and its second stack takes {shapes['fc2.0.weight'][1]}, and this "
            f"architecture's second stack takes the input concatenated with 256 features ({in_len + 256})"
        )
    mlp = VbtsMlp(in_len=in_len, out_len=int(shapes["fc2.6.weight"][0]), n_pe=n_pe, input_depth=False)
    mlp.load_state_dict(stated)
    return mlp.to(device).eval()


def read_reference(path: str | Path, *, height: int, width: int) -> np.ndarray:
    """Reads the picture a pad's appearance is a residual against, as ``(height, width, 3)`` float32 in ``[0, 1]``.

    A ``.npy`` is read as it is; anything else goes through ``PIL``, which is the declared pin this framework already
    decodes a stored image with. The shape is checked against the grid, because Taccel's own renderer reshapes its
    network's answer *to the reference image's* shape — so a reference at another resolution silently changes what the
    pad's image is, which is precisely the failure a shape check turns into a message.

    Args:
        path: The image.
        height: The grid's height [px].
        width: The grid's width [px].

    Returns:
        The reference image [-], float32.

    Raises:
        ValueError: If the image is not the grid's shape, or has no three channels.
    """
    path = Path(path)
    if path.suffix == ".npy":
        image = np.load(path)
    else:
        from PIL import Image

        image = np.asarray(Image.open(path).convert("RGB"))
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{path} is a colour image of shape (h, w, 3), and this one is {image.shape}")
    if image.shape[:2] != (height, width):
        raise ValueError(
            f"{path} is {image.shape[0]} x {image.shape[1]} and the pad's grid is {height} x {width}; a reference "
            f"picture is what the network's residual is added to, so one at another resolution is a different sensor"
        )
    if image.max() > 1.0:
        image = image / 255.0
    return image
