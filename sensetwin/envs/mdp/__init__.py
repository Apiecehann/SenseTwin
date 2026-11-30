"""The warp MDP library for manipulation tasks.

Upstream's warp-first MDP inventory (``isaaclab_experimental.envs.mdp``) covers classic RL and locomotion terms only:
there is **no** object-pose observation, no goal/relative observation, no gripper observation, no reach/lift/place
reward, no success termination and no binary gripper action. Everything a pick-and-place needs is here.

Two rules apply to every term in this package (see the Module 02 design, §T8):

* terms are ``func(env, out, **params) -> None`` writing into a pre-allocated ``out`` buffer;
* terms are pure warp — no ``wp.to_torch``, no torch arithmetic, no allocation, no lazy asset properties — because
  they run inside CUDA-graph-captured manager stages.

Asset state is read through **Tier-1, capture-safe** accessors only: ``joint_pos``, ``joint_vel``,
``root_link_pose_w``, ``body_link_pose_w``, ``body_com_vel_w``, ``root_com_vel_w``.

:mod:`tasks.mdp.cameras` is the one term that is not about asset state: a camera's frame, which the renderer produced
outside the captured stage and which a warp kernel copies into the observation's own buffer. It obeys the same two
rules, and for a sharper reason than style: a stage body runs under **Warp** CUDA-graph capture, so anything that is not
a ``wp.launch`` happens once at capture time and never again.
"""

import sensetwin.envs.mdp.actions as actions
import sensetwin.envs.mdp.cameras as cameras
import sensetwin.envs.mdp.observations as observations
import sensetwin.envs.mdp.rewards as rewards
import sensetwin.envs.mdp.state as state
import sensetwin.envs.mdp.terminations as terminations

__all__ = ["actions", "cameras", "observations", "rewards", "state", "terminations"]
