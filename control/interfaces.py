"""The controller contract: what a run steps an environment with.

``Controller`` is a runtime-checkable protocol, not a base class: anything with ``act`` (and optionally ``reset``) is a
controller, which keeps a model policy's own framework (a training loop, a VLA runtime) free to be whatever it is. The
implementations that ship here are :mod:`control.base`'s two fixtures and :mod:`control.scripted`'s two tiered experts.

**One optional attribute is deliberately not in the protocol.** An episode ends on a different step per environment, so
a vectorised run resets a *slice* of the batch and tells each controller which slice. A controller whose state is per
environment — a model policy's action chunk is the clearest case — can act on exactly that slice. A controller whose
state is one schedule shared by every environment cannot: the scripted expert's phase plan is one, and resetting it
because environment 3 finished would restart the phases of every other environment mid-episode. So the *caller* asks,
through an attribute rather than a method:

* ``resets_per_environment = True`` means "``reset(env_ids)`` may name a subset, and I will honour it";
* absent (the default) means "only reset me when the whole batch turns over".

Putting the flag in the protocol would make it a required member, and ``isinstance(x, Controller)`` — which a test
asserts for every controller — would then be false for the ones that do not have it. The distinction is real and it is a
property of the controller, so it is an attribute, read with :func:`control.base.resets_per_environment`.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch

__all__ = ["Controller"]


@runtime_checkable
class Controller(Protocol):
    """Produces actions for a vectorised environment."""

    def act(self, env: Any) -> torch.Tensor:
        """Returns one action per environment.

        Args:
            env: The environment to act in.

        Returns:
            A ``(num_envs, action_dim)`` tensor on the environment's device.
        """
        ...

    def reset(self, env_ids: Any = None) -> None:
        """Notifies the controller that environments were reset.

        Args:
            env_ids: Indices of the reset environments, or ``None`` for all of them.
        """
        ...
