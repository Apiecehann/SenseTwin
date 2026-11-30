"""Reset-time sampling for the move-cup task: cup layout and per-environment task assignment.

This runs in the environment's Python reset path, **outside** the CUDA-graph-captured manager stages, which is why it
uses torch and bounded rejection sampling rather than a device kernel: the reference implementation's "redraw until no
two cups overlap" loop has no capture-safe equivalent without carrying an unbounded loop into a kernel. Everything the
step loop reads afterwards lives in pre-allocated device arrays.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sensetwin.envs.kit import identity_quat_xyzw
from sensetwin.envs.move_cup.assets import CUP_BASE_XY, CUP_COLORS, CupSpawnMode, TABLE_HEIGHT, cup_spawn_z

__all__ = ["CupLayout", "TaskAssignment", "identity_quat_xyzw", "sample_cup_layout", "sample_task_assignment"]


@dataclass(frozen=True, slots=True)
class CupLayout:
    """Sampled cup poses.

    Attributes:
        local_xy: Cup ``xy`` positions in the environment frame [m], shape ``(n_envs, n_cups, 2)``.
        z: Cup centre height [m], shape ``(n_cups,)``.
        attempts: Redraw attempts used before the separation constraint was satisfied, shape ``(n_envs,)``.
    """

    local_xy: torch.Tensor
    z: torch.Tensor
    attempts: torch.Tensor


@dataclass(frozen=True, slots=True)
class TaskAssignment:
    """Per-environment discrete task choice.

    Attributes:
        target_slot: Collection body index of the cup to move, shape ``(n_envs,)``.
        reference_slot: Collection body index of the reference cup, shape ``(n_envs,)``.
        side_sign: ``+1`` to place on ``+y``, ``-1`` on ``-y``, shape ``(n_envs,)``.
    """

    target_slot: torch.Tensor
    reference_slot: torch.Tensor
    side_sign: torch.Tensor


def _base_xy_tensor(device: torch.device) -> torch.Tensor:
    """Returns the nominal cup ``xy`` anchors as a ``(n_cups, 2)`` tensor.

    Args:
        device: Torch device.

    Returns:
        The anchors [m].
    """
    return torch.tensor([CUP_BASE_XY[color] for color in CUP_COLORS], dtype=torch.float32, device=device)


def sample_cup_layout(
    *,
    num_envs: int,
    device: torch.device,
    noise: float,
    min_distance: float,
    max_attempts: int,
    spawn_mode: CupSpawnMode = CupSpawnMode.PROXY,
    generator: torch.Generator | None = None,
) -> CupLayout:
    """Samples a per-environment cup layout with a minimum pairwise separation.

    Mirrors the reference implementation: each cup is jittered uniformly by ``+/- noise``; a layout is accepted only
    when every pair of cups is at least ``min_distance`` apart, and the draw is repeated a bounded number of times.

    Args:
        num_envs: Number of environments.
        device: Torch device.
        noise: Uniform half-range of the ``xy`` jitter [m].
        min_distance: Minimum pairwise ``xy`` distance [m]. ``0`` disables the constraint.
        max_attempts: Maximum redraws per environment [-].
        spawn_mode: Which cup is being spawned, because **the two modes do not share an origin** — see
            :func:`tasks.move_cup.assets.cup_spawn_z`. This used to be hard-coded to the proxy's convention, which put
            a reference cup's *base* at ``0.5 * CUP_HEIGHT`` = **45 mm above the table** so that every reset **dropped
            it**, and a cup dropped 45 mm bounces, tilts and lands wherever the solver leaves it.
        generator: Optional torch RNG for reproducibility.

    Returns:
        The sampled layout.
    """
    anchors = _base_xy_tensor(device)
    num_cups = anchors.shape[0]
    offsets = torch.zeros((num_envs, num_cups, 2), dtype=torch.float32, device=device)
    attempts = torch.zeros((num_envs,), dtype=torch.int32, device=device)

    if noise > 0.0:
        pending = torch.ones((num_envs,), dtype=torch.bool, device=device)
        for attempt in range(max(1, max_attempts)):
            if not bool(pending.any()):
                break
            draw = torch.empty((num_envs, num_cups, 2), dtype=torch.float32, device=device).uniform_(
                -noise, noise, generator=generator
            )
            offsets = torch.where(pending.view(-1, 1, 1), draw, offsets)
            attempts = torch.where(pending, torch.full_like(attempts, attempt + 1), attempts)
            pending = ~_separation_ok(anchors + offsets, min_distance)

    z = torch.full((num_cups,), cup_spawn_z(spawn_mode), device=device)
    return CupLayout(local_xy=anchors + offsets, z=z, attempts=attempts)


def _separation_ok(local_xy: torch.Tensor, min_distance: float) -> torch.Tensor:
    """Returns which environments satisfy the pairwise separation constraint.

    Args:
        local_xy: Cup ``xy`` positions, shape ``(n_envs, n_cups, 2)``.
        min_distance: Minimum pairwise distance [m].

    Returns:
        Boolean mask of shape ``(n_envs,)``.
    """
    if min_distance <= 0.0:
        return torch.ones(local_xy.shape[0], dtype=torch.bool, device=local_xy.device)
    delta = local_xy.unsqueeze(2) - local_xy.unsqueeze(1)
    distances = torch.linalg.vector_norm(delta, dim=-1)
    num_cups = local_xy.shape[1]
    eye = torch.eye(num_cups, dtype=torch.bool, device=local_xy.device)
    distances = distances.masked_fill(eye, float("inf"))
    return distances.amin(dim=(1, 2)) >= min_distance


def sample_task_assignment(
    *,
    num_envs: int,
    device: torch.device,
    target_cup: str,
    reference_cup: str,
    placement_side: str,
    generator: torch.Generator | None = None,
) -> TaskAssignment:
    """Samples which cup is moved, which cup is the reference, and which side to place on.

    Args:
        num_envs: Number of environments.
        device: Torch device.
        target_cup: ``"random"`` or a cup name.
        reference_cup: ``"random"`` or a cup name; must differ from the resolved target.
        placement_side: ``"left"``, ``"right"`` or ``"random"``.
        generator: Optional torch RNG for reproducibility.

    Returns:
        The sampled assignment.

    Raises:
        ValueError: If a fixed target and reference cup are equal.
    """
    num_cups = len(CUP_COLORS)
    index_of = {name: index for index, name in enumerate(CUP_COLORS)}

    if target_cup == "random":
        target_slot = torch.randint(0, num_cups, (num_envs,), device=device, generator=generator).to(torch.int32)
    else:
        target_slot = torch.full((num_envs,), index_of[target_cup], dtype=torch.int32, device=device)

    if reference_cup == "random":
        draws = torch.randint(0, num_cups - 1, (num_envs,), device=device, generator=generator).to(torch.int32)
        # Map the draw onto the cup indices excluding the target: skip over the target slot.
        reference_slot = torch.where(draws >= target_slot, draws + 1, draws)
    else:
        reference_slot = torch.full((num_envs,), index_of[reference_cup], dtype=torch.int32, device=device)
        if target_cup != "random" and target_cup == reference_cup:
            raise ValueError("target_cup and reference_cup must differ")

    if placement_side == "random":
        side_sign = torch.where(
            torch.rand((num_envs,), device=device, generator=generator) < 0.5,
            torch.full((num_envs,), 1.0, device=device),
            torch.full((num_envs,), -1.0, device=device),
        )
    else:
        side_sign = torch.full((num_envs,), 1.0 if placement_side == "left" else -1.0, device=device)

    return TaskAssignment(
        target_slot=target_slot, reference_slot=reference_slot, side_sign=side_sign.to(torch.float32)
    )
