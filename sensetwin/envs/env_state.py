"""The device arrays the MDP reads, and the robot indices they are addressed by.

Allocated once, at construction, and never re-bound, so their pointers stay stable across CUDA-graph capture: the slot
arrays, the goal, the success counters and the episode clock. Torch tensors are allocated first and the warp arrays are
zero-copy views of them, so Python-side writes during a reset are immediately visible to the kernels with no copy step.
:data:`EE_BODY_EXPR` lives here because this is the module that reads it.
"""

from __future__ import annotations

import torch
import warp as wp

from sensetwin.robots.franka import FRANKA_EE_BODY
from sensetwin.envs.cfg import ARM_JOINTS, GRIPPER_JOINTS
import sensetwin.envs.mdp.state as st

EE_BODY_EXPR = FRANKA_EE_BODY


class _DeviceState:
    # ------------------------------------------------------------------ device state

    def _all_env_ids(self) -> torch.Tensor:
        """Returns the indices of every environment.

        Returns:
            An ``int64`` tensor on the environment device.
        """
        return torch.arange(self.num_envs, dtype=torch.int64, device=self.device)

    def _allocate_task_state(self) -> None:
        """Allocates the device arrays the MDP kernels read and resolves the robot's joint/body indices.

        Raises:
            RuntimeError: If the scene does not contain the expected assets, or the joint/body names do not resolve.
        """
        scene = self.scene
        robot = scene["robot"]

        from sensetwin.robots.profiles import robot_profile
        profile = robot_profile(getattr(self.cfg, "robot", "franka_panda"))
        arm_ids, arm_names = robot.find_joints([profile.arm_joints], preserve_order=True)
        finger_ids, finger_names = robot.find_joints([profile.gripper_joints], preserve_order=True)
        if len(finger_names) == 0:
            raise RuntimeError(f"no gripper joints matched {GRIPPER_JOINTS!r} on the robot")
        if len(arm_names) != 7:
            raise RuntimeError(f"expected 7 arm joints matching {ARM_JOINTS!r}, found {arm_names}")
        self.arm_joint_ids = arm_ids
        self.finger_joint_ids = finger_ids

        ee_ids, ee_names = robot.find_bodies([profile.hand_body], preserve_order=True)
        if len(ee_names) == 0:
            raise RuntimeError(f"no end-effector body matched {EE_BODY_EXPR!r} on the robot")

        for name in self.object_names:
            if name not in scene.keys():
                raise RuntimeError(f"scene has no object {name!r}; found {sorted(scene.keys())}")

        device = self.device
        num_envs = self.num_envs

        self.ee_body_id = int(ee_ids[0])
        self.finger_joint_ids_wp = st.to_int32_warp(finger_ids, device=device)
        self.arm_joint_ids_torch = torch.tensor(arm_ids, dtype=torch.int64, device=device)

        self._target_slot_torch = torch.zeros((num_envs,), dtype=torch.int32, device=device)
        self._reference_slot_torch = torch.zeros((num_envs,), dtype=torch.int32, device=device)
        self._side_sign_torch = torch.zeros((num_envs,), dtype=torch.float32, device=device)
        self._reference_pos_torch = torch.zeros((num_envs, 3), dtype=torch.float32, device=device)
        self._hold_torch = torch.zeros((num_envs,), dtype=torch.int32, device=device)
        self._first_success_torch = torch.full((num_envs,), -1, dtype=torch.int32, device=device)
        self._step_count_torch = torch.zeros((num_envs,), dtype=torch.int32, device=device)
        self._episode_return_torch = torch.zeros((num_envs,), dtype=torch.float32, device=device)

        self.target_slot_wp = wp.from_torch(self._target_slot_torch, dtype=wp.int32)
        self.reference_slot_wp = wp.from_torch(self._reference_slot_torch, dtype=wp.int32)
        self.side_sign_wp = wp.from_torch(self._side_sign_torch, dtype=wp.float32)
        self.reference_reset_pos_wp = wp.from_torch(self._reference_pos_torch, dtype=wp.float32)
        self.success_hold_wp = wp.from_torch(self._hold_torch, dtype=wp.int32)
        self.first_success_step_wp = wp.from_torch(self._first_success_torch, dtype=wp.int32)
        self.step_count_wp = wp.from_torch(self._step_count_torch, dtype=wp.int32)
