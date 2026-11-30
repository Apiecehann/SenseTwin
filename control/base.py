"""The two trivial controller fixtures, and how a reset's scope is read.

``ZeroController`` is the neutral action, used to verify that an environment runs at all; ``RandomController`` is
uniform noise in ``[-1, 1]``, used to verify that actions reach the physics. Neither demonstrates the task - the
scripted expert that does is :mod:`control.scripted`.

The contract they satisfy is :mod:`control.interfaces`, which also states why ``resets_per_environment`` is an attribute
rather than a member of the protocol. :func:`resets_per_environment` is the reader the callers use, and it is here
rather than beside the protocol because it is a question about an *implementation*.
"""

from __future__ import annotations

from typing import Any

import torch

__all__ = ["RandomController", "ZeroController", "resets_per_environment"]


def resets_per_environment(controller: Any) -> bool:
    """Returns whether a controller can honour a reset of a *slice* of the batch.

    The distinction the runtime needs and cannot get from a method signature: ``reset(env_ids)`` names a subset, and a
    controller whose state is per environment acts on exactly that subset, while one whose state is a single schedule
    shared by every environment cannot. Only the controller knows which it is, so it says so with the attribute
    described in this module's docstring.

    Args:
        controller: Any controller.

    Returns:
        True when the controller declares ``resets_per_environment``.
    """
    return bool(getattr(controller, "resets_per_environment", False))


class ZeroController:
    """Emits zeros: the neutral action, which holds the robot at its default pose.

    With ``JointPositionAction(use_default_offset=True)`` a zero action means "stay where you are", so this is the
    cheapest way to check that an environment steps without the controller being responsible for anything.
    """

    def act(self, env: Any) -> torch.Tensor:
        """Returns zeros.

        Args:
            env: The environment to act in.

        Returns:
            A zero ``(num_envs, action_dim)`` tensor.
        """
        return torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)

    def reset(self, env_ids: Any = None) -> None:
        """Does nothing; zeros need no state.

        Args:
            env_ids: Ignored.
        """


class RandomController:
    """Emits uniform noise in ``[-1, 1]``, drawn from a seeded generator.

    Used to prove that actions actually reach the physics (a random arm moves) and to generate the uninteresting
    rollouts an evaluation harness must not mistake for success.

    Attributes:
        generator: The torch generator, so a run's noise is reproducible from its seed.
    """

    def __init__(self, seed: int | None = None, scale: float = 1.0) -> None:
        """Initialises the controller.

        Args:
            seed: Seed for the generator; ``None`` leaves it unseeded.
            scale: Half-range of the uniform noise [-].
        """
        self.scale = float(scale)
        self.generator = torch.Generator(device="cpu")
        if seed is not None:
            self.generator.manual_seed(int(seed))

    def act(self, env: Any) -> torch.Tensor:
        """Returns uniform noise.

        Args:
            env: The environment to act in.

        Returns:
            A ``(num_envs, action_dim)`` tensor in ``[-scale, scale]`` on the environment's device.
        """
        shape = (env.num_envs, env.action_manager.total_action_dim)
        noise = torch.rand(shape, generator=self.generator, dtype=torch.float32)
        return (2.0 * noise - 1.0).to(env.device) * self.scale

    def reset(self, env_ids: Any = None) -> None:
        """Does nothing; the generator is a single stream.

        Args:
            env_ids: Ignored.
        """
