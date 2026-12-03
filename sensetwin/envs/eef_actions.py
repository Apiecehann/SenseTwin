"""End-effector observations and delta actions for Pi0.5."""

from __future__ import annotations

import torch
import warp as wp

from sensetwin.math.rotation import quat_to_matrix


class _EefChannels:
    """Exposes live EEF state and converts base-frame deltas to tasks."""

    def gripper_channel_actions(
        self,
        widths: torch.Tensor,
    ) -> torch.Tensor:
        """Converts absolute gripper openings to the width command."""
        return _gripper_opening_to_channel(
            widths,
            closed=float(self.cfg.gripper_closed_q),
            opened=float(self.cfg.gripper_open_q),
        )

    def eef_state_observation(self, state_dim: int) -> torch.Tensor:
        """Returns the base-frame tool state in OpenPI's EEF format."""
        servo = self._eef_servo()
        robot = self.scene["robot"]
        poses = robot.data.body_link_pose_w.torch
        root = robot.data.root_link_pose_w.torch
        return _eef_state(
            servo.position(self),
            poses[:, self.ee_body_id, 3:7],
            root[:, :3],
            root[:, 3:7],
            _gripper_width(self),
            state_dim,
        )

    def delta_eef_channels(
        self,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Converts a base-frame EEF delta row to joint/gripper channels."""
        _validate_delta_actions(actions)
        servo = self._eef_servo()
        robot = self.scene["robot"]
        root = robot.data.root_link_pose_w.torch
        target_position, target_rotation = _delta_eef_target(
            servo.position(self),
            servo.rotation(self),
            quat_to_matrix(root[:, 3:7]),
            actions,
        )
        return servo.act(
            self,
            target_position,
            target_rotation,
            actions[:, 6],
        )

    def _eef_servo(self):
        """Returns the cached pose servo used by the EEF action adapter."""
        servo = getattr(self, "_pi05_eef_servo", None)
        if servo is None:
            from sensetwin.envs.controllers.cartesian import PoseServo

            servo = PoseServo(self)
            self._pi05_eef_servo = servo
        return servo


def _gripper_width(env) -> torch.Tensor:
    """Returns the physical gripper opening from joint feedback."""
    from sensetwin.envs.mdp.robotiq import gripper_position_warp

    positions = wp.to_torch(gripper_position_warp(env))
    return positions[:, list(env.finger_joint_ids)].mean(
        dim=1,
        keepdim=True,
    )


def _gripper_opening_to_channel(
    widths: torch.Tensor,
    *,
    closed: float,
    opened: float,
) -> torch.Tensor:
    """Maps physical openings in metres to commands in ``[-1, 1]``."""
    span = opened - closed
    if span <= 0.0:
        raise ValueError(
            "gripper open endpoint must exceed the closed endpoint"
        )
    command = 2.0 * (widths - closed) / span - 1.0
    return command.clamp(-1.0, 1.0)


def _eef_state(
    position: torch.Tensor,
    orientation: torch.Tensor,
    root_position: torch.Tensor,
    root_orientation: torch.Tensor,
    gripper: torch.Tensor,
    state_dim: int,
) -> torch.Tensor:
    """Builds the 8D or 10D EEF state expected by OpenPI."""
    base_rotation = quat_to_matrix(root_orientation)
    position = torch.einsum(
        "nij,nj->ni",
        base_rotation.transpose(1, 2),
        position - root_position,
    )
    orientation = _quat_multiply(
        _quat_conjugate(root_orientation),
        orientation,
    )
    pose = _pose_state(position, orientation, int(state_dim))
    return torch.cat([pose, gripper], dim=-1).to(torch.float32)


def _pose_state(
    position: torch.Tensor,
    orientation: torch.Tensor,
    state_dim: int,
) -> torch.Tensor:
    """Encodes a base-frame pose as quaternion or rotation columns."""
    if state_dim == 8:
        return torch.cat([position, orientation], dim=-1)
    if state_dim == 10:
        rotation = quat_to_matrix(orientation)
        return torch.cat(
            [position, rotation[:, :, 0], rotation[:, :, 1]],
            dim=-1,
        )
    raise ValueError(f"delta_eef state_dim must be 8 or 10; got {state_dim}")


def _delta_eef_target(
    current_position: torch.Tensor,
    current_rotation: torch.Tensor,
    base_rotation: torch.Tensor,
    actions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the base-frame delta applied to the current tool pose."""
    delta_rotation = _rotvec_to_matrix(actions[:, 3:6])
    relative_world = (
        base_rotation
        @ delta_rotation
        @ base_rotation.transpose(1, 2)
    )
    target_position = current_position + torch.einsum(
        "nij,nj->ni",
        base_rotation,
        actions[:, :3],
    )
    return target_position, relative_world @ current_rotation


def _validate_delta_actions(actions: torch.Tensor) -> None:
    """Checks the one-row seven-channel delta contract."""
    _validate_delta_shape(actions)
    _validate_delta_values(actions)


def _validate_delta_shape(actions: torch.Tensor) -> None:
    if actions.ndim != 2 or int(actions.shape[-1]) != 7:
        raise ValueError(
            "a delta EEF row must be (num_envs, 7); got "
            f"{tuple(actions.shape)}"
        )


def _validate_delta_values(actions: torch.Tensor) -> None:
    if not bool(torch.isfinite(actions).all()):
        raise ValueError("delta EEF action contains NaN or Inf")


def _quat_conjugate(quat: torch.Tensor) -> torch.Tensor:
    """Returns xyzw quaternion conjugates."""
    return torch.cat([-quat[:, :3], quat[:, 3:4]], dim=-1)


def _quat_multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Multiplies xyzw quaternions, preserving the left-to-right order."""
    lx, ly, lz, lw = left.unbind(dim=-1)
    rx, ry, rz, rw = right.unbind(dim=-1)
    x = lw * rx + lx * rw + ly * rz - lz * ry
    y = lw * ry - lx * rz + ly * rw + lz * rx
    z = lw * rz + lx * ry - ly * rx + lz * rw
    w = lw * rw - lx * rx - ly * ry - lz * rz
    return torch.stack([x, y, z, w], dim=-1)


def _rotvec_to_matrix(rotvec: torch.Tensor) -> torch.Tensor:
    """Converts a batch of rotation vectors to matrices."""
    angle = torch.linalg.norm(rotvec, dim=-1, keepdim=True)
    axis = rotvec / angle.clamp(min=1.0e-9)
    x, y, z = axis.unbind(dim=-1)
    zeros = torch.zeros_like(x)
    skew = torch.stack(
        [
            torch.stack([zeros, -z, y], dim=-1),
            torch.stack([z, zeros, -x], dim=-1),
            torch.stack([-y, x, zeros], dim=-1),
        ],
        dim=-2,
    )
    identity = torch.eye(
        3,
        dtype=rotvec.dtype,
        device=rotvec.device,
    ).expand(int(rotvec.shape[0]), 3, 3)
    return (
        identity
        + torch.sin(angle)[..., None] * skew
        + (1.0 - torch.cos(angle))[..., None] * (skew @ skew)
    )
