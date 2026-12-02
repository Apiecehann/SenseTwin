"""Warp action terms.

Upstream's warp-first action library ships ``JointPositionAction`` and ``JointEffortAction`` only; the gripper actions
exist on the stable torch path exclusively. A parallel-jaw gripper needs a single channel driving both jaws together,
and upstream's ``JointPositionAction`` gives one channel *per joint* — two identical channels here, which would change
the task's action dimension and with it the spec. This module ports the missing term to warp, following the upstream
two-stage contract:

* ``process_actions(actions, action_offset)`` — once per environment step: read this term's one channel out of the
  manager's shared action buffer, and expand it to absolute joint targets.
* ``apply_actions()`` — once per simulation step: write the targets to the articulation.

The config class lives in this module on purpose: ``{DIR}`` in ``class_type`` expands to the *declaring* module's
parent package, so keeping the config and the term together makes the resolution unambiguous.

**The channel is a width, not a sign.** ``a = -1`` commands the closed endpoint, ``a = +1`` the open one, and anything
between is interpolated, so a controller can ask for any width and hold it. The earlier term was binary and that turned out
to be the blocker on a real grasp rather than a simplification: with only "open" and "closed" a controller cannot say *stop
where you are*, so it cannot stop the close on measured contact, and it cannot ask for a slower rate either. At this
task's contact stiffness (≈94 kN/m) one 0.5 mm step changes the normal force by ~47 N, so a *force-limited* grip needs a
rate the controller can choose — a fast approach to contact and a slow press past it; see ``docs/04-hardware``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import warp as wp

if TYPE_CHECKING:
    from isaaclab.assets.articulation import Articulation

from sensetwin.sim.backends import ActionTerm, ActionTermCfg, configclass, resolve_matching_names_values
import sensetwin.envs.mdp.state as st

if TYPE_CHECKING:
    from sensetwin.sim.backends import ManagerBasedEnvWarp

__all__ = ["GripperWidthAction", "GripperWidthActionCfg"]


@wp.kernel
def _zero_masked_2d(mask: wp.array(dtype=wp.bool), values: wp.array(dtype=wp.float32, ndim=2)):
    """Zeroes rows of a 2D buffer where the mask is set."""
    env_id, col = wp.tid()
    if mask[env_id]:
        values[env_id, col] = 0.0


@wp.kernel
def _reset_gripper_target_to_open(
    mask: wp.array(dtype=wp.bool),
    open_command: wp.array(dtype=wp.float32),
    processed: wp.array(dtype=wp.float32, ndim=2),
):
    """Restores the gripper target to the open width for the masked environments."""
    env_id, j = wp.tid()
    if mask[env_id]:
        processed[env_id, j] = open_command[j]


@configclass
class GripperWidthActionCfg(ActionTermCfg):
    """Configuration for a parallel-jaw gripper commanded by width.

    Attributes:
        joint_names: Gripper joint names or regular expressions, driven together.
        open_expr: Joint command for the fully open configuration, keyed by joint name expression.
        closed_expr: Joint command for the fully closed configuration, keyed by joint name expression. This is the
            *closed endpoint of the channel*, not necessarily the mechanical stop: a task sets it to the grasp width
            it wants the controller to be able to reach, which is what makes the grip force selectable.
        max_close_step: Largest fall of the commanded width per call [m]. ``None`` lets the channel move freely, which
            is what a controller that ramps its own trajectory wants; a value is a safety limit for a controller that emits
            steps.
    """

    joint_names: list[str] | None = None
    open_expr: dict[str, float] | None = None
    closed_expr: dict[str, float] | None = None
    max_close_step: float | None = None
    class_type: type["GripperWidthAction"] | str = "{DIR}.actions:GripperWidthAction"

    def __post_init__(self):
        if self.joint_names is None:
            raise ValueError("GripperWidthActionCfg.joint_names is required")
        if self.open_expr is None or self.closed_expr is None:
            raise ValueError("GripperWidthActionCfg requires both open_expr and closed_expr")
        if self.max_close_step is not None and self.max_close_step <= 0.0:
            raise ValueError(f"max_close_step must be positive when set, got {self.max_close_step}")


@wp.kernel
def _process_gripper_width_kernel(
    actions: wp.array(dtype=wp.float32, ndim=2),
    action_offset: int,
    open_command: wp.array(dtype=wp.float32),
    closed_command: wp.array(dtype=wp.float32),
    max_close_step: float,
    raw_out: wp.array(dtype=wp.float32, ndim=2),
    processed_out: wp.array(dtype=wp.float32, ndim=2),
):
    """Expands one width channel into absolute gripper joint targets.

    The channel is clipped to ``[-1, 1]`` before it is used, so an out-of-range action saturates at an endpoint instead
    of driving the jaws past their mechanical stop.

    Args:
        actions: The action manager's shared buffer, shape ``(num_envs, total_action_dim)``.
        action_offset: Column index of this term's channel.
        open_command: ``(num_joints,)`` joint targets for the fully open configuration.
        closed_command: ``(num_joints,)`` joint targets for the fully closed configuration.
        max_close_step: Largest fall per call [m]; ``<= 0`` disables the limit.
        raw_out: ``(num_envs, 1)`` the raw channel, for diagnostics.
        processed_out: ``(num_envs, num_joints)`` the resolved target.
    """
    env_id = wp.tid()
    a = wp.min(wp.max(actions[env_id, action_offset], -1.0), 1.0)
    raw_out[env_id, 0] = a

    unit = 0.5 * (a + 1.0)
    for j in range(open_command.shape[0]):
        target = closed_command[j] + unit * (open_command[j] - closed_command[j])
        if max_close_step > 0.0:
            floor = processed_out[env_id, j] - max_close_step
            processed_out[env_id, j] = wp.max(target, floor)
        else:
            processed_out[env_id, j] = target


class GripperWidthAction(ActionTerm):
    """Parallel-jaw gripper action for the warp-first environment path, commanded by width."""

    cfg: GripperWidthActionCfg
    _asset: "Articulation"

    def __init__(self, cfg: GripperWidthActionCfg, env: "ManagerBasedEnvWarp"):
        """Initialises the term.

        Args:
            cfg: Term configuration.
            env: Environment the term belongs to.
        """
        super().__init__(cfg, env)
        self._asset: Articulation = env.scene[cfg.asset_name]
        joint_ids, joint_names = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        self._joint_ids_wp = st.to_int32_warp(joint_ids, device=self.device)
        self._num_joints = len(joint_names)

        self._open_command = self._command_array(cfg.open_expr, joint_names, "open_expr")
        self._closed_command = self._command_array(cfg.closed_expr, joint_names, "closed_expr")

        # action_dim is 1: the controller emits one width; both jaws follow it.
        self._raw_actions = wp.zeros((self.num_envs, self.action_dim), dtype=wp.float32, device=self.device)
        self._processed_actions = wp.zeros((self.num_envs, self._num_joints), dtype=wp.float32, device=self.device)
        self._max_close_step = 0.0 if cfg.max_close_step is None else float(cfg.max_close_step)
        self._all_envs = wp.array(np.ones(self.num_envs, dtype=bool), dtype=wp.bool, device=self.device)
        # A new episode starts with the jaws open; leaving this to the channel would start it wherever the last
        # episode's action left it.
        self.reset(None)

    def _command_array(self, expr: dict[str, float], joint_names: list[str], label: str) -> wp.array:
        """Resolves a name-expression command dict into a dense device buffer.

        Args:
            expr: Command expression keyed by joint name expressions.
            joint_names: Resolved joint names, in order.
            label: Config field name, used in error messages.

        Returns:
            A device buffer of shape ``(num_joints,)``.

        Raises:
            ValueError: If the expression does not cover every gripper joint.
        """
        index_list, name_list, value_list = resolve_matching_names_values(expr, joint_names)
        if len(index_list) != self._num_joints:
            missing = set(joint_names) - set(name_list)
            raise ValueError(
                f"{label} does not resolve all gripper joints for {self.cfg.asset_name}; missing: {missing}"
            )
        values = [0.0] * self._num_joints
        for index, value in zip(index_list, value_list):
            values[index] = float(value)
        return wp.array(values, dtype=wp.float32, device=self.device)

    @property
    def action_dim(self) -> int:
        """Number of action channels consumed by this term (always ``1``)."""
        return 1

    @property
    def raw_actions(self) -> wp.array:
        """Raw width channel, clipped to ``[-1, 1]``, shape ``(num_envs, 1)``."""
        return self._raw_actions

    @property
    def processed_actions(self) -> wp.array:
        """Absolute joint targets, shape ``(num_envs, num_gripper_joints)``."""
        return self._processed_actions

    @property
    def open_width(self) -> float:
        """Joint position of the fully open endpoint [m]."""
        return float(self._open_command.numpy()[0])

    @property
    def closed_width(self) -> float:
        """Joint position of the fully closed endpoint [m]."""
        return float(self._closed_command.numpy()[0])

    def width_to_action(self, width: float) -> float:
        """Converts an absolute joint position into this term's channel value ``[-1, 1]``.

        The inverse of :meth:`process_actions`, for a controller that decides a *width* and has to emit a channel.

        Args:
            width: Per-jaw joint position [m].

        Returns:
            The channel value, unclipped so a caller can see that it asked for something out of range.
        """
        span = self.open_width - self.closed_width
        if span == 0.0:
            return 0.0
        return 2.0 * (width - self.closed_width) / span - 1.0

    def process_actions(self, actions: wp.array, action_offset: int = 0) -> None:
        """Expands the width channel at *action_offset* into joint targets.

        Args:
            actions: The action manager's shared buffer, shape ``(num_envs, total_action_dim)``.
            action_offset: Column index of this term's channel.
        """
        wp.launch(
            kernel=_process_gripper_width_kernel,
            dim=self.num_envs,
            inputs=[
                actions,
                int(action_offset),
                self._open_command,
                self._closed_command,
                self._max_close_step,
                self._raw_actions,
                self._processed_actions,
            ],
            device=self.device,
        )

    def apply_actions(self) -> None:
        """Writes the resolved joint targets to the articulation."""
        self._asset.set_joint_position_target_index(target=self._processed_actions, joint_ids=self._joint_ids_wp)

    def reset(self, env_mask: wp.array | None = None) -> None:
        """Clears the raw channel and resets the target to the open width for the selected environments.

        Args:
            env_mask: Boolean device mask, or ``None`` to clear every environment.
        """
        if env_mask is None:
            self._raw_actions.fill_(0.0)
        else:
            wp.launch(
                kernel=_zero_masked_2d,
                dim=(self.num_envs, self.action_dim),
                inputs=[env_mask, self._raw_actions],
                device=self.device,
            )
        wp.launch(
            kernel=_reset_gripper_target_to_open,
            dim=(self.num_envs, self._num_joints),
            inputs=[self._all_envs if env_mask is None else env_mask, self._open_command, self._processed_actions],
            device=self.device,
        )
