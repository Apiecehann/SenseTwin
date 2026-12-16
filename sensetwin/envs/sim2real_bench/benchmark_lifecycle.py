"""Reset, step and episode lifecycle for native Bench environments."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import torch

from sensetwin.envs.sim2real_bench.benchmark_state import (
    BenchTaskContext,
    EpisodeState,
)
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec


class _LifecycleMixin:
    """Implements the environment contract over one batched scene."""

    def reset(
        self,
        *,
        seed: int | None = None,
        env_ids: Iterable[int] | None = None,
    ) -> None:
        ids = self._ids(env_ids)
        for env_id in ids.tolist():
            chosen = int(seed if seed is not None else env_id)
            self._episodes[env_id] = EpisodeState(
                *self._episode_state(env_id, self._sample(chosen))
            )
        self._write_reset(ids)
        self._simulate_reset()
        self._reset_sensors(ids)

    def step(
        self,
        action: torch.Tensor,
        *,
        render: bool = True,
    ) -> tuple[Any, torch.Tensor, Any, Any, dict]:
        """Applies one batch action and advances one control step."""
        self._apply_targets(self._targets(action))
        self.advance(render=render)
        rewards = torch.zeros(self.num_envs, device=self.device)
        self._finish_successes(rewards)
        return None, rewards, False, False, {"log": {}}

    def advance(self, *, render: bool = False) -> dict[str, Any]:
        """Advances one control step after a controller wrote targets."""
        self.scene.write_data_to_sim()
        for values in (*self._last_pair_forces.values(), *self._last_pad_forces.values()):
            values.zero_()
        if hasattr(self, "_last_jaw_forces_6d"):
            self._last_jaw_forces_6d.zero_()
        self._advance_physics(int(self.cfg.decimation), render=render, sample_contacts=True)
        self._sync_context_forces()
        for state in self._episodes:
            ctx = state.context
            if ctx.collision_gate is not None:
                ctx.collision_gate.sample(ctx.step_idx, ctx.phase)
            if ctx.on_post_physics is not None:
                ctx.on_post_physics(ctx)
        return {
            "pair_forces": self._last_pair_forces,
            "pad_forces": self._last_pad_forces,
        }

    def settle(self, steps: int = 8, *, render: bool = False) -> None:
        """Settles the current worlds through the shared physics core."""
        self._advance_physics(int(steps), render=render)

    def contact_forces(self) -> dict[str, dict[str, torch.Tensor]]:
        """Returns the latest pair and pad force batches."""
        return {
            "pair": self._last_pair_forces,
            "pad": self._last_pad_forces,
        }

    def contact_force_per_env(self) -> torch.Tensor:
        """Returns peak resolved contact force per environment."""
        totals = torch.zeros(self.num_envs, device=self.device)
        for values in self._last_pair_forces.values():
            totals = torch.maximum(totals, values)
        for values in self._last_pad_forces.values():
            totals = torch.maximum(totals, values)
        return totals

    def jaw_forces_6d(self) -> np.ndarray:
        """Returns peak-norm 6D world jaw contact forces `(E, 6)` `[left_xyz, right_xyz]` [N]."""
        if hasattr(self, "_last_jaw_forces_6d"):
            return (
                self._last_jaw_forces_6d.detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
        return np.zeros((self.num_envs, 6), dtype=np.float32)

    def _advance_physics(self, steps: int, *, render: bool, sample_contacts: bool = False) -> None:
        count = max(0, int(steps))
        for sub in range(count):
            self.sim.step(render=bool(render and sub == count - 1))
            self.scene.update(float(self.cfg.sim.dt))
            if sample_contacts:
                self._read_contact_peaks()
                for state in self._episodes:
                    ctx = state.context
                    if ctx.collision_gate is not None:
                        ctx.collision_gate.contacts(ctx.step_idx)
                    if ctx.on_contact_substep is not None:
                        ctx.pair_forces.update({
                            name: float(values[ctx.env_id].item())
                            for name, values in self._last_pair_forces.items()
                        })
                        ctx.on_contact_substep(ctx, ctx.time_s + (sub + 1) * self.cfg.sim.dt)

    def _read_contact_peaks(self) -> None:
        self._read_monitor_peaks(
            self.pair_monitors,
            self._last_pair_forces,
        )
        self._read_monitor_peaks(
            self.pad_monitors,
            self._last_pad_forces,
        )
        self._read_jaw_vector_peaks()

    def _read_jaw_vector_peaks(self) -> None:
        monitors = getattr(self, "jaw_monitors", None)
        if not monitors or not hasattr(self, "_last_jaw_forces_6d"):
            return
        cur = torch.zeros((self.num_envs, 6), device=self.device, dtype=torch.float32)
        for name, monitor in monitors.items():
            low = str(name).lower()
            slot = slice(3, 6) if low.endswith("right") else slice(0, 3)
            if hasattr(monitor, "read_vector"):
                vec = torch.nan_to_num(monitor.read_vector()).to(dtype=torch.float32)
            else:
                mag = torch.nan_to_num(monitor.read()).clamp_min(0.0).to(dtype=torch.float32)
                vec = torch.stack((torch.zeros_like(mag), torch.zeros_like(mag), mag), dim=-1)
            cur[:, slot] = cur[:, slot] + vec
        for slot in (slice(0, 3), slice(3, 6)):
            prev_n = torch.linalg.norm(self._last_jaw_forces_6d[:, slot], dim=-1, keepdim=True)
            cur_n = torch.linalg.norm(cur[:, slot], dim=-1, keepdim=True)
            self._last_jaw_forces_6d[:, slot] = torch.where(
                cur_n >= prev_n,
                cur[:, slot],
                self._last_jaw_forces_6d[:, slot],
            )

    def _read_monitor_peaks(
        self,
        monitors: dict[str, Any],
        target: dict[str, torch.Tensor],
    ) -> None:
        for name, monitor in monitors.items():
            values = torch.nan_to_num(monitor.read()).clamp_min(0.0)
            target[name] = torch.maximum(target[name], values)

    def _sync_context_forces(self) -> None:
        for env_id, state in enumerate(self._episodes):
            state.context.pair_forces = {
                name: float(values[env_id].item())
                for name, values in self._last_pair_forces.items()
            }

            state.context.pad_forces = {
                name: float(values[env_id].item()) for name, values in self._last_pad_forces.items()
            }
            state.context.max_finger_force = max(state.context.pad_forces.values(), default=0.0)

    def drain_episodes(self) -> list[dict[str, Any]]:
        """Returns each completed environment once."""
        events = []
        for state in self._episodes:
            if state.event is not None:
                events.append(state.event)
                state.event = None
        return events

    def close(self) -> None:
        """Drops episode references and frees the process-wide simulator."""
        self._episodes.clear()
        if hasattr(self.sim, "clear_instance"):
            self.sim.clear_instance()

    def _ids(self, env_ids: Iterable[int] | None) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        return torch.as_tensor(
            list(env_ids), dtype=torch.int64, device=self.device
        )

    def _sample(self, seed: int) -> EpisodeSpec:
        if self.task.sample_episode is None:
            return EpisodeSpec(
                seed=int(seed),
                variant_id=int(self.variant_id),
            )
        rng = np.random.default_rng(int(seed))
        return self.task.sample_episode(
            rng,
            int(self.variant_id),
            int(seed),
        )

    def _episode_state(
        self,
        env_id: int,
        spec: EpisodeSpec | None = None,
    ) -> tuple[EpisodeSpec, BenchTaskContext]:
        episode = spec or EpisodeSpec(seed=int(env_id), variant_id=0)
        context = BenchTaskContext(
            task=self.task,
            sim=self.sim,
            scene=self.scene,
            servo=self.servo,
            pair_monitors=self.pair_monitors,
            pad_forces={name: 0.0 for name in self.pad_monitors},
            max_finger_force=0.0,
            on_contact_substep=None,
            on_post_physics=None,
            collision_gate=None,
            pair_forces={
                name: 0.0 for name in self.pair_monitors
            },
            dt=float(self.cfg.sim.dt) * int(self.cfg.decimation),
            step_idx=0,
            time_s=0.0,
            device=str(self.device),
            custom_events=[],
            custom_activity=0.0,
            custom_speed=0.0,
            fill_fraction=0.0,
            phase="init",
            ep_spec=episode,
            env_id=int(env_id),
        )
        context.emit = lambda energy, kind="event": (
            context.custom_events.append(
                (float(context.time_s), float(energy), str(kind))
            )
        )
        return episode, context

    def _write_reset(self, ids: torch.Tensor) -> None:
        # Indexed writes mark the worlds for Newton to clear warm starts in forward().
        self._reset_robots(ids)
        self._reset_entities(ids)

    def _reset_robots(self, ids: torch.Tensor) -> None:
        names = (
            ("robot",)
            if self.task.robot_mode == "franka_robotiq"
            else ("robot_left", "robot_right")
        )
        for name in names:
            robot = self.scene[name]
            default = robot.data.default_joint_pos.torch[ids].clone()
            self._add_robot_noise(default, name, ids)
            robot.write_joint_position_to_sim_index(
                position=default, env_ids=ids
            )
            robot.write_joint_velocity_to_sim_index(
                velocity=torch.zeros_like(default), env_ids=ids
            )
            target = robot.data.joint_pos_target.torch.clone()
            target[ids] = default
            robot.set_joint_position_target(target)

    def _add_robot_noise(
        self,
        positions: torch.Tensor,
        name: str,
        ids: torch.Tensor,
    ) -> None:
        for row, env_id in enumerate(ids.tolist()):
            noise = self._episodes[env_id].spec.robot_joint_noise.get(name)
            if noise is None:
                continue
            values = torch.tensor(
                noise,
                dtype=positions.dtype,
                device=positions.device,
            )
            arm_ids = self._arm_ids(name)
            limits = self.scene[name].data.joint_pos_limits.torch[env_id, arm_ids]
            positions[row, arm_ids] = (positions[row, arm_ids] + values).clamp(
                limits[:, 0] + 0.05, limits[:, 1] - 0.05,
            )

    def _arm_ids(self, name: str) -> list[int]:
        if self.task.robot_mode == "franka_robotiq":
            return self.servo.arm_ids
        return getattr(self.servo, name.removeprefix("robot_")).arm_ids

    def _reset_entities(self, ids: torch.Tensor) -> None:
        origins = self.scene.env_origins[ids]
        for name in self.scene.benchmark_entity_names:
            entity = self.scene[name]
            if not hasattr(entity, "write_root_pose_to_sim_index"):
                continue
            poses = self._entity_poses(name, ids, origins)
            entity.write_root_pose_to_sim_index(
                root_pose=poses, env_ids=ids
            )
            velocity = torch.zeros(
                (len(ids), 6), dtype=torch.float32, device=self.device
            )
            entity.write_root_velocity_to_sim_index(
                root_velocity=velocity, env_ids=ids
            )

    def _entity_poses(
        self,
        name: str,
        ids: torch.Tensor,
        origins: torch.Tensor,
    ) -> torch.Tensor:
        rows = []
        for row, env_id in enumerate(ids.tolist()):
            raw = self._episodes[env_id].spec.entity_poses.get(name)
            values = self.scene[name].data.default_root_state.torch[env_id, :7].clone()
            if raw is not None:
                values = torch.tensor(
                    raw, dtype=torch.float32, device=self.device
                )
            values[:3] += origins[row]
            rows.append(values)
        return torch.stack(rows)

    def _simulate_reset(self) -> None:
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(0.0)

    def _reset_sensors(self, ids: torch.Tensor) -> None:
        from sensetwin.sensors.vision.camera_sample import (
            reset_camera_sample,
        )

        for view in self.cfg.sensors.views:
            reset_camera_sample(self.scene[f"camera_{view}"], ids)
        self._reset_audio_traces()

    def _reset_audio_traces(self) -> None:
        for name in self.cfg.sensors.audio_observe:
            sensor = self.scene[f"audio_{name}"]
            if hasattr(sensor, "reset_traces"):
                sensor.reset_traces()
