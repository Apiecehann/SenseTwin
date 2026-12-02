"""Compose a wave's action tensor from slot controllers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from sensetwin.runtime.wave_runtime import WaveRuntime


def actions(runtime: WaveRuntime) -> torch.Tensor:
    """Returns one action tensor for every environment."""
    env = runtime.env
    values = torch.zeros(
        (env.num_envs, env.action_manager.total_action_dim),
        dtype=torch.float32,
        device=env.device,
    )
    for index, controller in enumerate(runtime.controllers):
        if runtime.done[index]:
            continue
        start, stop = runtime.ranges[index]
        values[start:stop] = _controller_values(
            env,
            controller,
            start,
            stop,
        )
    return values


def _controller_values(
    env: Any,
    controller: Any,
    start: int,
    stop: int,
) -> torch.Tensor:
    proposed = controller.act(env)
    if isinstance(proposed, torch.Tensor):
        return proposed[start:stop].to(
            device=env.device,
            dtype=torch.float32,
        )
    values = torch.as_tensor(
        proposed,
        device=env.device,
        dtype=torch.float32,
    )
    return values[start:stop]
