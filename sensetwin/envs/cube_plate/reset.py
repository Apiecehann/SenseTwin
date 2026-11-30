"""Reset-time sampling for the cube-in-plate task: where the cube and the plate stand, and which side the plate is on.

This runs in the environment's Python reset path, **outside** the CUDA-graph-captured manager stages, which is why it
uses torch rather than a device kernel: everything the step loop reads afterwards lives in pre-allocated device arrays,
and a reset is the one moment Python is allowed to write them.

**The side and the layout are drawn together, and that is the whole of this module's shape.** The plate's position is
*conditional on the side* — it is ``+y`` or ``-y`` by the side draw — so a function that sampled the layout without the
side would have to be handed one, and two functions that must agree about a random draw are two chances to disagree.
One call returns both.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sensetwin.envs.cube_plate.assets import CUBE_BASE_XY, PLATE_OFFSET_Y, cube_half_height, plate_spawn_z
from sensetwin.envs.kit import TABLE_HEIGHT

__all__ = ["ObjectLayout", "PlateAssignment", "sample_layout", "sample_plate_side"]


@dataclass(frozen=True, slots=True)
class ObjectLayout:
    """Sampled object poses.

    Attributes:
        local_xy: Object ``xy`` positions in the environment frame [m], shape ``(n_envs, 2, 2)``, in slot order.
        z: Object origin heights [m], shape ``(2,)``, in slot order.
    """

    local_xy: torch.Tensor
    z: torch.Tensor


@dataclass(frozen=True, slots=True)
class PlateAssignment:
    """Per-environment plate side.

    Attributes:
        side_sign: ``+1`` for the plate on ``+y`` (left), ``-1`` on ``-y`` (right), shape ``(n_envs,)``.
    """

    side_sign: torch.Tensor


def _z_tensor(device: torch.device) -> torch.Tensor:
    """Returns the two objects' origin heights at spawn [m], in slot order.

    Args:
        device: Torch device.

    Returns:
        ``(2,)`` heights.
    """
    return torch.tensor(
        [TABLE_HEIGHT + cube_half_height(), plate_spawn_z()],
        dtype=torch.float32,
        device=device,
    )


def sample_plate_side(
    *, num_envs: int, device: torch.device, placement_side: str, generator: torch.Generator | None = None
) -> PlateAssignment:
    """Draws which side of the cube the plate stands on.

    Args:
        num_envs: Number of environments.
        device: Torch device.
        placement_side: ``"left"``, ``"right"`` or ``"random"``.
        generator: Optional torch RNG for reproducibility.

    Returns:
        The sampled sides.

    Raises:
        ValueError: If *placement_side* is none of the three.
    """
    if placement_side == "random":
        left = torch.rand((num_envs,), device=device, generator=generator) < 0.5
        side_sign = torch.where(left, 1.0, -1.0)
    elif placement_side == "left":
        side_sign = torch.full((num_envs,), 1.0, device=device)
    elif placement_side == "right":
        side_sign = torch.full((num_envs,), -1.0, device=device)
    else:
        raise ValueError(f"placement_side must be left, right or random, got {placement_side!r}")
    return PlateAssignment(side_sign=side_sign.to(torch.float32))


def sample_layout(
    *,
    num_envs: int,
    device: torch.device,
    placement_side: str,
    cube_noise: float,
    plate_noise: float,
    plate_offset: float = PLATE_OFFSET_Y,
    min_plate_offset: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[ObjectLayout, PlateAssignment]:
    """Samples where the cube and the plate stand, and which side the plate is on.

    The cube is jittered uniformly by ``+/- cube_noise`` about its nominal centre; the plate by ``+/- plate_noise``
    about a point ``plate_offset`` to the side the draw picked, and at least ``min_plate_offset`` away from the cube, so
    that a wide noise cannot put the plate under the cube. No pairwise separation *redraw* is needed — unlike the cup
    family's three-object layout, the two objects' nominal offsets are 9.5 cm apart at the closest and the noise cannot
    close that — so this samples in one pass and reports ``attempts`` as 0 rather than pretending to a loop it does not
    run.

    Args:
        num_envs: Number of environments.
        device: Torch device.
        placement_side: ``"left"``, ``"right"`` or ``"random"``.
        cube_noise: Uniform half-range of the cube's ``xy`` jitter [m].
        plate_noise: Uniform half-range of the plate's ``xy`` jitter [m].
        plate_offset: Nominal distance from the cube's centre to the plate's centre [m].
        min_plate_offset: Smallest distance from the cube's centre the plate may be drawn at [m]. ``0`` disables the
            clamp.
        generator: Optional torch RNG for reproducibility.

    Returns:
        The object layout and the drawn sides.
    """
    assignment = sample_plate_side(
        num_envs=num_envs, device=device, placement_side=placement_side, generator=generator
    )
    side = assignment.side_sign

    def jitter(shape: tuple[int, ...]) -> torch.Tensor:
        """Returns a uniform draw over ``[-1, 1]`` of *shape*, or zeros when the caller asked for no noise."""
        if shape[0] == 0:
            return torch.zeros(shape, dtype=torch.float32, device=device)
        return torch.empty(shape, dtype=torch.float32, device=device).uniform_(-1.0, 1.0, generator=generator)

    cube_xy = torch.tensor(CUBE_BASE_XY, dtype=torch.float32, device=device).view(1, 2) + cube_noise * jitter(
        (num_envs, 2)
    )

    plate_xy = torch.tensor(CUBE_BASE_XY, dtype=torch.float32, device=device).view(1, 2) + plate_noise * jitter(
        (num_envs, 2)
    )
    lateral = plate_offset + plate_noise * jitter((num_envs,))
    if min_plate_offset > 0.0:
        lateral = torch.clamp(lateral, min=min_plate_offset)
    plate_xy = torch.stack([plate_xy[:, 0], side * lateral], dim=-1)

    local_xy = torch.stack([cube_xy, plate_xy], dim=1)  # (n, 2, 2)
    return ObjectLayout(local_xy=local_xy, z=_z_tensor(device)), assignment
