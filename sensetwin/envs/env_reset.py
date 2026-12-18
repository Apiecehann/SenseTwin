"""The reset chain and the step: the park, the settle, the episode write-back and the resample.

A reset is several moments in a fixed order — the finished episode is recorded before the upstream chain overwrites the
counters, the arm is re-based onto the pose the plant's own servo holds, the gel pads are re-seated after the robot is
teleported, the family resamples its own layout, and the appearance is drawn — and :meth:`_ResetChain.step` is the one
call that advances the scene between them.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch

from sensetwin.sensors.tactile.backends.newton_pad import place_pads
from sensetwin.robots.hold import settle_pose
from sensetwin.envs.kit import identity_quat_xyzw


class _ResetChain:
    # ------------------------------------------------------------------ reset

    def _write_object_poses(self, local: torch.Tensor, ids: torch.Tensor) -> None:
        """Writes object poses, given positions in the environment frame.

        Args:
            local: ``(n, num_objects, 3)`` positions relative to each environment's origin [m].
            ids: The environments being written.
        """
        origins = self.scene.env_origins[ids]  # (n, 3)
        world = local + origins.unsqueeze(1)
        quat = identity_quat_xyzw(len(ids) * len(self.object_names), self.device).reshape(
            len(ids), len(self.object_names), 4
        )
        poses = torch.cat([world, quat], dim=-1).contiguous()  # (n, num_objects, 7)
        zero_vel = torch.zeros((len(ids), 6), dtype=torch.float32, device=self.device)
        for slot, name in enumerate(self.object_names):
            asset = self.scene[name]
            asset.write_root_link_pose_to_sim_index(root_pose=poses[:, slot, :], env_ids=ids)
            asset.write_root_link_velocity_to_sim_index(root_velocity=zero_vel, env_ids=ids)

    def _park_poses(self) -> torch.Tensor:
        """Returns where the objects are parked while the plant settles [m], shape ``(num_objects, 3)``.

        In the **environment frame**, in slot order, each at its own spawn height. What the family chooses, and the
        reasons are the family's: the park has to be off the arm's path, on the table, and unable to satisfy the task's
        success predicate.

        Raises:
            NotImplementedError: Always; a family must implement it.
        """
        raise NotImplementedError(f"{type(self).__name__} must state where its objects are parked")

    def _park_objects(self, ids: torch.Tensor) -> None:
        """Moves the objects to their park positions while the plant settles.

        Args:
            ids: The environments being written.
        """
        row = self._park_poses().to(device=self.device, dtype=torch.float32)
        self._write_object_poses(row.unsqueeze(0).expand(int(ids.numel()), -1, -1), ids)

    def _settle_robot(self) -> None:
        """Measures the pose the arm's own servo holds, once, and stores it for every later reset.

        A position servo settles where its spring balances the arm's weight, not where it was commanded — 0.220 rad and
        152 mm at the tool on this plant — so a reset that writes the task's named pose is followed by the arm falling
        out of it. The measurement is a property of the plant rather than of the episode (the arm's mass and gains do
        not change between resets), so it is taken once, here, with the objects parked; :meth:`_reset_idx` then re-bases
        every reset onto it. See :func:`hardware.robots.hold.settle_pose` for why the window is a window.
        """
        if not bool(getattr(self.cfg, "robot_settle_at_reset", True)):
            return

        robot = self.scene["robot"]
        ids = self._all_env_ids()
        self._park_objects(ids)

        action = torch.zeros((self.num_envs, self.action_manager.total_action_dim), device=self.device)
        action[:, -1] = 1.0  # the gripper open, which is where the gripper channel resets anyway
        arm = self.arm_joint_ids_torch
        # The settle is not an episode, so the episode clock must not run: a play config's horizon can be a couple of
        # hundred steps, and a time-out in the middle would reset the scene — re-placing the objects under the arm being
        # measured — and file the settle as a finished episode.
        clock = getattr(self, "episode_length_buf", None)
        episodes = len(self.episode_log)

        def advance() -> None:
            if clock is not None:
                clock.zero_()
            self.step(action)

        pose, steps, deviation = settle_pose(lambda: robot.data.joint_pos.torch[:, arm], advance)
        self.arm_hold_joint_pos = pose.clone()
        self.arm_settle_steps = int(steps)
        self.arm_settle_deviation = float(deviation)
        if len(self.episode_log) != episodes:
            raise RuntimeError(
                "an episode ended while the arm was settling, so the pose measured is not the plant's: the objects are "
                "parked clear of the arm so no termination can fire, and the episode clock is held at zero, so this "
                "means one of those assumptions broke"
            )

        # The settle advanced the scene; put the counters back so the reset below does not file it as an episode.
        self._step_count_torch.zero_()
        self._episode_return_torch.zero_()
        self.reset()

    def _rebase_arm_to_hold_pose(self, ids: torch.Tensor) -> None:
        """Re-writes the arm at the measured hold pose, carrying over the reset event's own joint offsets.

        The upstream reset chain writes ``default + offset``; re-basing the offset onto the hold pose keeps what the
        event randomises — the episode still starts from a slightly different arm pose each time — while removing the
        fall out of the pose it wrote, which is a 152 mm transient the task never asked for rather than randomisation.

        Args:
            ids: The environments being reset.
        """
        if self.arm_hold_joint_pos is None:
            return
        robot = self.scene["robot"]
        arm = self.arm_joint_ids_torch
        default = robot.data.default_joint_pos.torch[ids][:, arm]
        written = robot.data.joint_pos.torch[ids][:, arm]
        robot.write_joint_position_to_sim_index(
            position=self.arm_hold_joint_pos[ids] + (written - default),
            joint_ids=arm,
            env_ids=ids,
        )

    def _resample_task(self, env_ids: Any) -> None:
        """Resamples this family's object layout and per-environment task assignment.

        Args:
            env_ids: Environments to resample.

        Raises:
            NotImplementedError: Always; a family must implement it.
        """
        raise NotImplementedError(f"{type(self).__name__} must sample its own object layout")

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None = None, *, env_mask: Any = None) -> None:
        """Records the finished episodes, runs the upstream reset chain, then resamples the objects and the task.

        The episode record is taken **before** the upstream reset chain, because that is the last moment the success
        latch, the step counter and the episode return still describe the episode that just ended.

        Args:
            env_ids: Environments being reset, or ``None`` for all of them.
            env_mask: Boolean device mask, forwarded to the upstream reset chain.
        """
        ids = (
            self._all_env_ids()
            if env_ids is None
            else torch.as_tensor(env_ids, dtype=torch.int64, device=self.device).reshape(-1)
        )
        self._record_episodes(ids)
        self._invalidate_force_snapshot()
        super()._reset_idx(ids, env_mask=env_mask)
        self._invalidate_force_snapshot()
        from sensetwin.sensors.vision.camera import camera_entity_name
        from sensetwin.sensors.vision.camera_sample import reset_camera_sample
        for view in self.cfg.sensors.views:
            reset_camera_sample(self.scene[camera_entity_name(view)], ids)
        if self.cfg.sensors.force_observe:
            import numpy as np
            if not hasattr(self, "_force_reset_step"):
                self._force_reset_step = np.full(int(self.num_envs), -1, dtype=np.int64)
            self._force_reset_step[ids.detach().cpu().numpy()] = int(self.sim.get_physics_step_count())
        self._rebase_arm_to_hold_pose(ids)
        # **A reset teleports the robot, so it re-seats the gel.** The reset chain writes the joints outright, and a pad
        # seated on the other side of that write has its stick vertices pinned to the new pose on the next sub-step with
        # the rest of the gel dragged after them. This is the last write to the robot's pose, so it is where the pads are
        # put back on their bodies (`deps.newton_pad.place_pads`).
        if self._pad_specs:
            place_pads()
        self._resample_task(ids)
        self._draw_appearance(ids)
        # Re-clear camera caches AFTER object resampling so `step 0` OVRTX RGB
        # immediately reflects the freshly teleported cube/plate pose.
        from sensetwin.sensors.vision.bvh_depth import invalidate_bvh_depth

        invalidate_bvh_depth(dynamic_only=True)
        for view in self.cfg.sensors.views:
            cam = self.scene[camera_entity_name(view)]
            reset_camera_sample(cam, ids)
            outdated = getattr(cam, "_is_outdated", None)
            if outdated is not None and len(ids) > 0:
                _mark_camera_outdated(outdated, ids, view)

    def step(self, action: torch.Tensor):
        """Steps the environment and accumulates the episode return.

        Args:
            action: ``(num_envs, action_dim)`` action tensor.

        Returns:
            The upstream step tuple ``(obs, reward, terminated, truncated, extras)``.
        """
        self._invalidate_force_snapshot()
        out = super().step(action)
        self._episode_return_torch += out[1]
        return out

    def _invalidate_force_snapshot(self) -> None:
        from sensetwin.envs.force_snapshot import invalidate_force_snapshot

        invalidate_force_snapshot(self)


def _mark_camera_outdated(outdated: Any, ids: torch.Tensor, view: str) -> None:
    try:
        import warp as wp

        out_t = wp.to_torch(outdated)
        out_t[ids] = True
    except Exception as exc:
        raise RuntimeError(
            f"failed to mark camera {view!r} outdated for reset "
            f"environment ids {ids.detach().cpu().tolist()}"
        ) from exc
