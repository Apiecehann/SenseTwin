"""Episode persistence adapters for collection waves."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np


class EpisodeMixin:
    def finish_episode(self, finished: dict[str, Any], step: int) -> None:
        """Finalizes one drained episode."""
        env = int(finished["env_id"])
        if not self.active[env]:
            self.session.ep_recorder.discard(env)
            return
        self.active[env] = False
        trial = self.trial_by_env[env]
        seed = self.session.trial_plan.seed_of(trial)
        success = bool(finished.get("success", False))
        self.session.trial_plan.report(trial, success)
        self.session.attempted_episodes += 1
        terminated = bool(finished.get("terminated", success))
        truncated = bool(finished.get("truncated", not terminated))
        if self.wave_index == 0 and env == 0:
            self.session.ep0_success = success
        if self.session.args.only_success and not success:
            reason = str(
                finished.get(
                    "reason",
                    "success"
                    if success
                    else (
                        "truncated" if truncated else "terminated"
                    ),
                )
            )
            self._discard_episode(
                trial,
                seed,
                env,
                step + 1,
                success,
                terminated,
                truncated,
                reason,
            )
            return
        if len(self.session.collected_episodes) >= self.session.target_eps:
            self.session.ep_recorder.discard(env)
            return
        reason = str(
            finished.get(
                "reason",
                "success"
                if success
                else ("truncated" if truncated else "terminated"),
            )
        )
        self._store_episode(
            env,
            trial,
            success,
            terminated,
            truncated,
            reason,
        )
        print(
            f"[sensetwin.collect] recorded episode "
            f"{len(self.session.collected_episodes)}"
            f"/{self.session.target_eps} "
            f"(wave={self.wave_index} env={env} "
            f"steps={self.session.collected_episodes[-1].length} "
            f"success={success})",
            flush=True,
        )

    def _discard_episode(
        self,
        trial: int,
        seed: int,
        env: int,
        steps: int,
        success: bool,
        terminated: bool,
        truncated: bool,
        reason: str,
    ) -> None:
        self.session.episode_outcomes.append(
            {
                "trial": trial,
                "seed": seed,
                "wave": self.wave_index,
                "env_id": env,
                "steps": steps,
                "success": success,
                "terminated": terminated,
                "truncated": truncated,
                "kept": False,
                "reason": reason,
            }
        )
        self.session.ep_recorder.discard(env)
        if not self.session.args.only_success:
            return
        print(
            f"[sensetwin.collect] wave {self.wave_index} env {env}: "
            f"skipped (success=False, reason={reason})",
            flush=True,
        )

    def _store_episode(
        self,
        env: int,
        trial: int,
        success: bool,
        terminated: bool,
        truncated: bool,
        reason: str,
    ) -> None:
        episode = self.session.ep_recorder.close(env, success=success)
        length = episode.length
        self._finish_audio(env, length)
        self.session.collected_episodes.append(
            replace(
                episode,
                index=len(self.session.collected_episodes),
            )
        )
        self.session.ep_video_records.append(
            {
                view: np.stack(self.cam_buf[env][view][:length], axis=0)
                for view in self.session.cfg.sensors.observe
            }
        )
        self.session.ep_sensed_records.append(
            self._series_map(env, length)
        )
        self.session.episode_outcomes.append(
            {
                "episode_index": len(self.session.collected_episodes) - 1,
                "trial": trial,
                "seed": self.session.trial_plan.seed_of(trial),
                "wave": self.wave_index,
                "env_id": env,
                "steps": length,
                "success": success,
                "terminated": terminated,
                "truncated": truncated,
                "kept": True,
                "reason": reason,
            }
        )

    def _finish_audio(self, env: int, length: int) -> None:
        if (self.wave_index, env) != (0, 0):
            return
        audio = self.session.audio_capture
        if audio is None or self.session.ep0_audio_saved:
            return
        audio.finish_episode(length)
        self.session.ep0_audio_saved = True

    def _series_map(self, env: int, length: int) -> dict[str, Any]:
        from sensetwin.learning.export.sensors import SensorSeries

        series: dict[str, Any] = {}
        for key, spec in self.session.specs.items():
            if spec["storage"] != "scalar":
                continue
            if (
                self.session.args.skip_depth_h5
                and spec["modality"] == "depth"
            ):
                continue
            series[key] = SensorSeries(
                values=np.stack(
                    self.sensed_buf[env][key]["values"][:length],
                    axis=0,
                ),
                timing=np.stack(
                    self.sensed_buf[env][key]["timing"][:length],
                    axis=0,
                ),
                pose=np.stack(
                    self.sensed_buf[env][key]["pose"][:length],
                    axis=0,
                ),
                spec=spec,
            )
        for key, spec in self.session.specs.items():
            if spec["modality"] != "tactile_rgb":
                continue
            series[key] = SensorSeries(
                values=np.stack(
                    self.cam_buf[env][spec["source"]][:length],
                    axis=0,
                ),
                timing=np.stack(
                    self.frame_timing_buf[env][key][:length],
                    axis=0,
                ),
                pose=np.stack(
                    self.frame_pose_buf[env][key][:length],
                    axis=0,
                ),
                spec=spec,
            )
        origin = (
            self.fps_pc_p[env][0][:3].tolist()
            if self.fps_pc_p[env]
            else [0.0, 0.0, 0.0]
        )
        series["pointcloud_fused:workspace"] = SensorSeries(
            values=np.stack(self.fps_pc_buf[env][:length], axis=0),
            timing=np.stack(self.fps_pc_t[env][:length], axis=0),
            pose=np.stack(self.fps_pc_p[env][:length], axis=0),
            spec=self._pointcloud_spec(origin),
        )
        series["force:jaw_6d"] = SensorSeries(
            values=np.stack(self.force_buf[env][:length], axis=0),
            timing=np.stack(self.force_t[env][:length], axis=0),
            pose=np.stack(self.force_p[env][:length], axis=0),
            spec={
                "group": "force",
                "source": "jaw_6d",
                "modality": "contact_force",
                "shape": [6],
                "dtype": "float32",
                "units": "N",
                "coordinate_frame": "world",
            },
        )
        if self._has_voxels(env):
            series["voxels:workspace"] = SensorSeries(
                values=np.stack(self.vox_buf[env][:length], axis=0),
                timing=np.stack(self.fps_pc_t[env][:length], axis=0),
                pose=np.stack(self.fps_pc_p[env][:length], axis=0),
                spec=self._voxel_spec(origin),
            )
        return series

    def finish_open_envs(self) -> None:
        """Records or discards environments still active at max steps."""
        for env in range(self.session.num_envs):
            if not self.active[env]:
                continue
            trial = self.trial_by_env[env]
            self.session.trial_plan.report(trial, False)
            self.session.attempted_episodes += 1
            if (
                not self.session.args.only_success
                and len(self.session.collected_episodes)
                < self.session.target_eps
            ):
                self._store_episode(
                    env,
                    trial,
                    False,
                    False,
                    True,
                    "max_steps_truncated",
                )
            else:
                self.session.episode_outcomes.append(
                    {
                        "trial": trial,
                        "seed": self.session.trial_plan.seed_of(trial),
                        "wave": self.wave_index,
                        "env_id": env,
                        "steps": int(self.session.args.max_steps),
                        "success": False,
                        "terminated": False,
                        "truncated": True,
                        "kept": False,
                        "reason": "max_steps_truncated",
                    }
                )
                self.session.ep_recorder.discard(env)

    def _pointcloud_spec(self, origin: list[float]) -> dict[str, Any]:
        from sensetwin.sensors.geometry.geometry_3d import (
            DEFAULT_WORKSPACE_BOUNDS,
        )

        return {
            "group": "pointcloud_fused",
            "source": "workspace",
            "modality": "pointcloud_xyzrgb",
            "shape": [int(self.session.args.fps_points), 6],
            "dtype": "float32",
            "units": "m,m,m,r01,g01,b01",
            "coordinate_frame": "env_local",
            "env_origin": origin,
            "bounds": [
                list(DEFAULT_WORKSPACE_BOUNDS[0]),
                list(DEFAULT_WORKSPACE_BOUNDS[1]),
            ],
            "voxel_leaf_m": 0.005,
            "num_points": int(self.session.args.fps_points),
            "fps_seed": 0,
            "depth_profile": str(self.session.args.depth_profile),
            "views": list(self.session.cfg.sensors.observe),
        }

    def _voxel_spec(self, origin: list[float]) -> dict[str, Any]:
        return {
            "group": "voxels",
            "source": "workspace",
            "modality": "voxel_occ_rgb",
            "shape": [*self.dense_vox_shape, 4],
            "dtype": "float32",
            "voxel_size_m": float(self.session.args.voxel_size_mm) * 1e-3,
            "coordinate_frame": "env_local",
            "env_origin": origin,
            "bounds": self._pointcloud_spec(origin)["bounds"],
            "depth_profile": str(self.session.args.depth_profile),
            "views": list(self.session.cfg.sensors.observe),
        }

    def _has_voxels(self, env: int) -> bool:
        return bool(
            self.session.args.export_dense_voxel_h5
            and self.vox_buf[env]
            and self.dense_vox_shape is not None
        )
