"""Live and synthetic environments for Twin26 rollouts."""

from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np
import torch

from sensetwin.envs.sim2real_bench.catalog import infer_track_from_task_id
from sensetwin.envs.sim2real_bench.collector_audio import synthesize_fast_audio_mel
from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    MEL_BINS,
    MEL_SILENCE_LOG10,
    CausalMelStream,
)
from sensetwin.learning.twin26.contracts import (
    CANONICAL_CONTROL_HZ,
    MIN_RESOLUTION_PX,
    ImageContract,
    codec_for_robot_mode,
)
from sensetwin.learning.twin26.data_manifest import REAL_QUAD_PAD_SUFFIXES
from sensetwin.learning.twin26.evaluation.physics import (
    TaskPhysicsMonitor,
    _flag_to_bool,
    _tensor_or_array_to_np,
)
from sensetwin.learning.twin26.evaluation.strata import extract_episode_causal_stratum


class LiveBenchmarkEnvAdapter:
    """Bridges native `BenchmarkEnv` (scalar/tensor 5-tuple `step`, `None` `reset`, `sensed` 3D capture, `root_link_pose_w`)."""

    IS_SYNTHETIC = False

    def __init__(
        self,
        raw_env: Any,
        *,
        image_hw: tuple[int, int] = (MIN_RESOLUTION_PX, MIN_RESOLUTION_PX),
        variant_env_builder: Callable[[int], Any] | None = None,
        initial_variant_id: int = 0,
    ) -> None:
        ImageContract().validate_hw(image_hw[0], image_hw[1], source="LiveBenchmarkEnvAdapter.image_hw")
        self.raw_env = raw_env
        self.task = raw_env.task
        self.task_id = str(self.task.task_id)
        self.robot_mode = str(self.task.robot_mode)
        self.codec = codec_for_robot_mode(self.robot_mode)
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self._variant_env_builder = variant_env_builder
        self._current_variant_id = int(initial_variant_id)
        self.mel_stream = CausalMelStream(sr=48000)
        self.physics_monitor = TaskPhysicsMonitor(self.task_id)
        self._expert: Any | None = None
        self._sensed_specs: Any | None = None
        self._step_idx: int = 0
        self._times: list[float] = []
        self._forces: list[float] = []
        self._speeds: list[float] = []
        self._activities: list[float] = []
        self._prev_entities: dict[str, np.ndarray] = {}
        self._tactile_baseline: np.ndarray | None = None
        self._episode_stratum: str | None = None
        self._seed: int = 0

    @classmethod
    def from_task_id(
        cls,
        task_id: str,
        *,
        width: int = MIN_RESOLUTION_PX,
        height: int = MIN_RESOLUTION_PX,
        tactile_res: tuple[int, int] = (MIN_RESOLUTION_PX, MIN_RESOLUTION_PX),
        device: str = "cuda:0",
        tactile_type: str = "xense",
        variant_id: int | None = None,
    ) -> "LiveBenchmarkEnvAdapter":
        ic = ImageContract()
        ic.validate_hw(height, width, source=f"LiveBenchmarkEnvAdapter.{task_id}.camera")
        ic.validate_hw(tactile_res[0], tactile_res[1], source=f"LiveBenchmarkEnvAdapter.{task_id}.tactile")

        from sensetwin.envs.sim2real_bench import all_tasks
        from sensetwin.envs.sim2real_bench.benchmark_config import benchmark_cfg
        from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv

        task = all_tasks()[task_id]
        use_tac = tactile_type != "none"
        num_variants = max(1, int(getattr(task, "num_variants", 1)))

        def _make_variant_env(vid: int):
            cfg = benchmark_cfg(
                task,
                num_envs=1,
                variant_id=int(vid),
                camera_profile="lab_real2sim",
                width=int(width),
                height=int(height),
                tactile_type=tactile_type if use_tac else "none",
                tactile_enabled=use_tac,
                tactile_res=(int(tactile_res[0]), int(tactile_res[1])),
                include_cameras=True,
                include_wrist=True,
                dual_wrist=(task.robot_mode == "aloha_bimanual"),
                device=device,
            )
            return BenchmarkEnv(cfg)

        init_vid = 0 if variant_id is None else int(variant_id)
        var_builder = _make_variant_env if (variant_id is None and num_variants > 1) else None
        return cls(
            _make_variant_env(init_vid),
            image_hw=(int(height), int(width)),
            variant_env_builder=var_builder,
            initial_variant_id=init_vid,
        )

    def _requires_pointcloud(self) -> bool:
        mod = str(getattr(self.task, "modality", "")).lower()
        return mod in ("geometric", "3d", "omni") or infer_track_from_task_id(self.task_id) in ("geometric", "omni")

    def reset(self, *, seed: int = 0) -> dict[str, Any]:
        self._seed = int(seed)
        num_variants = max(1, int(getattr(self.task, "num_variants", 1)))
        if self._variant_env_builder is not None and num_variants > 1:
            desired_vid = int(self._seed) % num_variants
            if desired_vid != self._current_variant_id:
                self.close()
                self.raw_env = self._variant_env_builder(desired_vid)
                self._current_variant_id = desired_vid
                self._sensed_specs = None
        self._step_idx = 0
        self._episode_stratum: str | None = None
        self._times.clear()
        self._forces.clear()
        self._speeds.clear()
        self._activities.clear()
        self._tactile_baseline = None
        self.mel_stream.reset()
        self.physics_monitor.install_and_init(self)

        self.raw_env.reset(seed=self._seed, env_ids=[0])
        ctx = self.raw_env.context(0)
        ctx.scripted = True
        self._expert = self.task.controller_factory(ctx)
        self.raw_env.settle(8)
        if self._sensed_specs is None and not hasattr(self.raw_env, "read_sensed"):
            try:
                from sensetwin.envs.sensed import sensed_specs

                self._sensed_specs = sensed_specs(self.raw_env, modalities=("rgb", "depth"))
            except Exception:
                self._sensed_specs = None

        self._prev_entities = self._read_entity_poses_map()
        return self._collect_observation(peak_pair=0.0, peak_pad={})

    def _read_entity_poses_map(self) -> dict[str, np.ndarray]:
        scene = getattr(self.raw_env, "scene", None)
        if scene is None:
            raise RuntimeError(f"LiveBenchmarkEnv for {self.task_id} has no scene — refusing zero object_poses")
        names = list(getattr(scene, "benchmark_entity_names", ()) or ())
        if not names:
            cfgs = getattr(scene, "benchmark_entity_cfgs", None) or {}
            names = list(cfgs.keys())
        if not names:
            raise RuntimeError(
                f"LiveBenchmarkEnv scene for {self.task_id} exposes no benchmark_entity_names or benchmark_entity_cfgs"
            )

        poses: dict[str, np.ndarray] = {}
        for name in sorted(names):
            ent = scene[name]
            data = getattr(ent, "data", None)
            if data is None:
                raise RuntimeError(f"Benchmark entity {name!r} in {self.task_id} has no .data")
            # Native BenchmarkEnv uses root_link_pose_w (collector_entities.py:45); fallback to root_pose_w for wrappers
            pose_src = getattr(data, "root_link_pose_w", None)
            if pose_src is None:
                pose_src = getattr(data, "root_pose_w", None)
            if pose_src is None:
                raise RuntimeError(
                    f"Benchmark entity {name!r} in {self.task_id} exposes neither root_link_pose_w nor root_pose_w"
                )
            arr = _tensor_or_array_to_np(pose_src).astype(np.float32).reshape(-1, 7)[0]
            if not np.isfinite(arr).all():
                raise RuntimeError(f"Non-finite pose on benchmark entity {name!r} in {self.task_id}: {arr}")
            poses[str(name)] = arr
        return poses

    def _flat_object_poses(self, poses_map: Mapping[str, np.ndarray] | None = None) -> np.ndarray:
        mp = poses_map if poses_map is not None else self._read_entity_poses_map()
        if not mp:
            raise RuntimeError(f"Empty entity pose map in {self.task_id} — refusing zero HandoffFingerprint")
        return np.concatenate([mp[k] for k in sorted(mp)], axis=0).astype(np.float32)

    def _measure_post_step_dynamics(self) -> tuple[float, dict[str, float], float, float, dict[str, np.ndarray]]:
        peak_pair = 0.0
        for val in getattr(self.raw_env, "_last_pair_forces", {}).values():
            peak_pair = max(peak_pair, float(_tensor_or_array_to_np(val).reshape(-1)[0]))
        peak_pad = {
            k: float(_tensor_or_array_to_np(v).reshape(-1)[0])
            for k, v in getattr(self.raw_env, "_last_pad_forces", {}).items()
        }
        cur_map = self._read_entity_poses_map()
        ctx = self.raw_env.context(0)
        max_spd = float(getattr(ctx, "custom_speed", 0.0))
        for k, cur_p in cur_map.items():
            if k in self._prev_entities:
                disp = float(np.linalg.norm(cur_p[:3] - self._prev_entities[k][:3]))
                max_spd = max(max_spd, disp * float(CANONICAL_CONTROL_HZ))
        self._prev_entities = cur_map
        custom_act = float(getattr(ctx, "custom_activity", 0.0))
        if custom_act > 0.0:
            active = custom_act
        elif peak_pair > 0.25 and max_spd > 0.025:
            active = float(min(1.0, max_spd / 0.15))
        else:
            active = 0.0
        return peak_pair, peak_pad, max_spd, active, cur_map

    def _read_cameras_dict(self) -> dict[str, np.ndarray]:
        views = tuple(self.raw_env.cfg.sensors.observe)
        flat = _tensor_or_array_to_np(self.raw_env.read_cameras())[0]
        h, w = self.image_hw
        per_view = h * w * 3
        imgs: dict[str, np.ndarray] = {}
        for idx, vname in enumerate(views):
            chunk = flat[idx * per_view : (idx + 1) * per_view].reshape(h, w, 3)
            imgs[vname] = np.clip(np.rint(chunk * 255.0), 0.0, 255.0).astype(np.uint8)
        return imgs

    def _read_tactile_pads(self, peak_pair: float, peak_pad: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        n_pads = len(self.codec.tactile_pads)
        h, w = self.image_hw
        if getattr(self.raw_env, "visual_tactile", None) is None:
            neutral = np.full((n_pads, h, w, 3), 128, dtype=np.uint8)
            return neutral, neutral.copy()

        snap = self.raw_env.tactile_read(
            0,
            force_n=max(peak_pad.values(), default=peak_pair),
            pad_forces=peak_pad or None,
        )
        if n_pads == 4 and "pads" in snap and all(k in snap["pads"] for k in REAL_QUAD_PAD_SUFFIXES):
            raw_pads = np.stack([snap["pads"][k].frame.rgb for k in REAL_QUAD_PAD_SUFFIXES], axis=0).astype(np.uint8)
        else:
            raw_pads = np.stack([snap["left"].frame.rgb, snap["right"].frame.rgb], axis=0).astype(np.uint8)
            if n_pads == 4 and raw_pads.shape[0] == 2:
                raise RuntimeError("Bimanual LiveBenchmarkEnv tactile_read returned only 2 pads instead of 4 quad pads")

        if self._tactile_baseline is None:
            self._tactile_baseline = raw_pads.astype(np.float32)
        diff = np.clip(np.rint((raw_pads.astype(np.float32) - self._tactile_baseline) * 2.0 + 128.0), 0.0, 255.0).astype(
            np.uint8
        )
        return diff, raw_pads

    def _capture_3d_pointcloud(self) -> np.ndarray:
        requires_3d = self._requires_pointcloud()
        if hasattr(self.raw_env, "capture_pointcloud_np"):
            pts = np.asarray(self.raw_env.capture_pointcloud_np(num_points=512), dtype=np.float32)
            if pts.ndim != 2 or pts.shape[1] < 3 or not np.isfinite(pts).all():
                raise RuntimeError(f"Invalid pointcloud shape/values from raw_env.capture_pointcloud_np: {pts.shape}")
            return pts

        try:
            from sensetwin.envs.pointcloud_capture import capture_pointclouds

            if hasattr(self.raw_env, "read_sensed"):
                sensed = self.raw_env.read_sensed()
            else:
                from sensetwin.envs.sensed import read_sensed, sensed_specs

                if self._sensed_specs is None:
                    self._sensed_specs = sensed_specs(self.raw_env, modalities=("rgb", "depth"))
                sensed = read_sensed(self.raw_env, self._sensed_specs)

            captured = capture_pointclouds(
                self.raw_env,
                (0,),
                sensed=sensed,
                num_points=512,
            )[0].points
            if captured is None:
                if requires_3d:
                    raise RuntimeError(
                        f"3D pointcloud capture returned None for required 3D/Omni task {self.task_id!r}"
                    )
                return np.zeros((512, 6), dtype=np.float32)
            pts = np.asarray(captured, dtype=np.float32)
            if not np.isfinite(pts).all():
                raise RuntimeError(f"Non-finite 3D pointcloud captured in {self.task_id!r}")
            return pts
        except Exception as exc:
            if requires_3d:
                raise RuntimeError(
                    f"Synchronized 3D pointcloud capture failed for required 3D/Omni task {self.task_id!r}: {exc}"
                ) from exc
            return np.zeros((512, 6), dtype=np.float32)

    def _synthesize_step_mel(self) -> np.ndarray:
        if not self._times:
            return np.full((MEL_BINS, 16, 1), MEL_SILENCE_LOG10, dtype=np.float32)
        from sensetwin.envs.sim2real_bench.contact_impacts import detect_contact_impacts

        ctx = self.raw_env.context(0)
        times_arr = np.asarray(self._times, dtype=np.float64)
        forces_arr = np.asarray(self._forces, dtype=np.float64)
        speeds_arr = np.asarray(self._speeds, dtype=np.float64)
        activities_arr = np.asarray(self._activities, dtype=np.float64)
        impulses = list(getattr(ctx, "custom_events", []))
        impulses.extend(detect_contact_impacts(times_arr, forces_arr, speeds_arr))
        impulses.sort(key=lambda item: item[0])
        mel_all = synthesize_fast_audio_mel(
            getattr(self.task, "audio_meta", None),
            times_arr,
            forces_arr,
            speeds_arr,
            activities_arr,
            impulses,
            max(0.1, len(self._times) / float(CANONICAL_CONTROL_HZ)),
            len(self._times),
            int(self._seed),
        )
        return mel_all[-1]

    def _collect_observation(
        self,
        *,
        peak_pair: float,
        peak_pad: dict[str, float],
        poses_map: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        raw_state = _tensor_or_array_to_np(self.raw_env.read_state())[0]
        policy_state = np.asarray(self.codec.sim_state_to_policy_state(raw_state), dtype=np.float32)
        imgs = self._read_cameras_dict()
        tac_diff, tac_raw = self._read_tactile_pads(peak_pair, peak_pad)
        mel = self._synthesize_step_mel()
        pc = self._capture_3d_pointcloud()
        flat_poses = self._flat_object_poses(poses_map)

        ctx = self.raw_env.context(0)
        ep_spec = getattr(ctx, "ep_spec", None)
        var_id = int(getattr(ep_spec, "variant_id", getattr(self.raw_env, "variant_id", self._current_variant_id)))
        if getattr(self, "_episode_stratum", None) is None:
            ep_params = getattr(ep_spec, "params", None)
            named_poses = getattr(ep_spec, "entity_poses", None) or poses_map or self._prev_entities
            self._episode_stratum = extract_episode_causal_stratum(
                self.task_id,
                var_id,
                ep_params,
                flat_poses,
                entity_poses=named_poses,
            )
        stratum = self._episode_stratum
        return {
            "state": policy_state,
            "images": imgs,
            "tactile": tac_diff,
            "tactile_raw": tac_raw,
            "pointcloud": pc,
            "audio_mel": mel,
            "object_poses": flat_poses,
            "peak_force_n": float(max(peak_pad.values(), default=peak_pair)),
            "variant_id": var_id,
            "causal_stratum": stratum,
        }

    def step_expert(self) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        if self._expert is None:
            raise RuntimeError("reset() must be called before step_expert()")
        ctx = self.raw_env.context(0)
        ctx.scripted = True
        ctx.step_idx = self._step_idx
        ctx.time_s = self._step_idx / float(CANONICAL_CONTROL_HZ)
        ctx.custom_activity = 0.0
        ctx.custom_speed = 0.0
        self._expert.step(ctx)
        self.raw_env.advance(render=True)
        self._step_idx += 1

        peak_pair, peak_pad, spd, active, poses_map = self._measure_post_step_dynamics()
        self._times.append(float(self._step_idx) / float(CANONICAL_CONTROL_HZ))
        self._forces.append(peak_pair)
        self._speeds.append(spd)
        self._activities.append(active)

        obs = self._collect_observation(peak_pair=peak_pair, peak_pad=peak_pad, poses_map=poses_map)
        success, metrics = self.raw_env.check_episode(0)
        return obs, bool(success), {"success": bool(success), **dict(metrics or {})}

    def step(self, policy_action: np.ndarray) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        ctx = self.raw_env.context(0)
        ctx.scripted = False
        # Clear any retained expert waypoint phase name or pending pitch stop target at handoff!
        ctx.phase = "policy_rollout"
        if hasattr(ctx, "turn_stop"):
            ctx.turn_stop = None
        ctx.step_idx = self._step_idx
        ctx.time_s = self._step_idx / float(CANONICAL_CONTROL_HZ)
        ctx.custom_activity = 0.0
        ctx.custom_speed = 0.0

        sim_target_1d = np.asarray(self.codec.policy_action_to_sim_target(policy_action), dtype=np.float32).reshape(
            1, self.codec.action_dim
        )
        target_t = torch.as_tensor(sim_target_1d, dtype=torch.float32, device=self.raw_env.device)

        if hasattr(self.raw_env, "step"):
            step_out = self.raw_env.step(target_t)
            if isinstance(step_out, tuple) and len(step_out) == 5:
                _, _, term, trunc, _ = step_out
                env_done = _flag_to_bool(term) or _flag_to_bool(trunc)
            else:
                env_done = False
        else:
            self.raw_env._apply_targets(target_t)
            self.raw_env.advance(render=True)
            env_done = False

        self._step_idx += 1
        raw_state = _tensor_or_array_to_np(self.raw_env.read_state())[0]
        policy_state = np.asarray(self.codec.sim_state_to_policy_state(raw_state), dtype=np.float32)

        peak_pair_pre = 0.0
        for val in getattr(self.raw_env, "_last_pair_forces", {}).values():
            peak_pair_pre = max(peak_pair_pre, float(_tensor_or_array_to_np(val).reshape(-1)[0]))
        poses_pre = self._read_entity_poses_map()
        self.physics_monitor.update_live_policy_physics(self.raw_env, poses_pre, policy_state, peak_pair_pre)

        peak_pair, peak_pad, spd, active, poses_map = self._measure_post_step_dynamics()
        self._times.append(float(self._step_idx) / float(CANONICAL_CONTROL_HZ))
        self._forces.append(peak_pair)
        self._speeds.append(spd)
        self._activities.append(active)

        obs = self._collect_observation(peak_pair=peak_pair, peak_pad=peak_pad, poses_map=poses_map)
        native_ok, metrics = self.raw_env.check_episode(0)
        success, out_metrics = self.physics_monitor.evaluate_policy_mode_override(
            self.raw_env,
            bool(native_ok),
            dict(metrics or {}),
            policy_state,
        )
        return obs, bool(success or env_done), {"success": bool(success), **out_metrics}

    def close(self) -> None:
        close_fn = getattr(self.raw_env, "close", None)
        if callable(close_fn):
            close_fn()


class SyntheticBenchEnv:
    """Deterministic `>=224x224` synthetic environment explicitly marked `IS_SYNTHETIC = True` (`publication_eligible=False`)."""

    IS_SYNTHETIC = True

    def __init__(
        self,
        *,
        task_id: str = "omni_03_snap_lock_lunchbox",
        robot_mode: str = "franka_robotiq",
        image_hw: tuple[int, int] = (MIN_RESOLUTION_PX, MIN_RESOLUTION_PX),
        max_steps: int = 24,
        handoff_step: int = 8,
    ) -> None:
        self.task_id = task_id
        self.robot_mode = robot_mode
        self.codec = codec_for_robot_mode(robot_mode)
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self.max_steps = int(max_steps)
        self.handoff_step = int(handoff_step)
        self._seed = 0
        self._step = 0
        self._variant_id = 0
        self._cue_sign = 1.0
        self._state = np.zeros((self.codec.state_dim,), dtype=np.float32)
        self._obj_pose = np.array([0.45, 0.0, 0.12, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self.closed = False

    def reset(self, *, seed: int = 0) -> dict[str, Any]:
        self._seed = int(seed)
        self._step = 0
        self._variant_id = int(self._seed % 2)
        self._cue_sign = 1.0 if (self._variant_id == 0) else -1.0
        self._state = np.zeros((self.codec.state_dim,), dtype=np.float32)
        self._state[-1] = 0.04
        self._obj_pose = np.array([0.45, 0.02 * self._cue_sign, 0.12, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return self.observe()

    def step_expert(self) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        act = self._state.copy()
        if self._step < self.handoff_step:
            act[0] += 0.02
        else:
            act[0] += 0.05 * self._cue_sign
        return self.step(act)

    def observe(self) -> dict[str, Any]:
        h, w = self.image_hw
        rng = np.random.default_rng((self._seed * 1009 + self._step) & 0xFFFFFFFF)
        rgb = np.full((h, w, 3), 120, dtype=np.uint8)
        rgb[:16, :16, 0] = np.uint8(128 + 40 * self._step % 100)
        imgs = {cam: rgb.copy() for cam in self.codec.cameras}

        n_pads = len(self.codec.tactile_pads)
        tac = np.full((n_pads, h, w, 3), 128, dtype=np.uint8)
        mel = np.full((MEL_BINS, 16, 1), MEL_SILENCE_LOG10, dtype=np.float32)
        force_n = 0.0

        if self._step in (max(0, self.handoff_step - 2), max(0, self.handoff_step - 1)):
            force_n = 4.5
            if self._cue_sign > 0:
                mel[32:, 8:, 0] = -1.5
                tac[:, 60:160, 60:160, 0] = 220
            else:
                mel[:32, 8:, 0] = -1.5
                tac[:, 60:160, 60:160, 2] = 36

        pc = rng.uniform(-0.1, 0.1, size=(256, 6)).astype(np.float32)
        pc[:, :3] += self._obj_pose[:3]
        pc[:, 3:] = 0.5
        return {
            "state": self._state.copy(),
            "images": imgs,
            "tactile": tac,
            "tactile_raw": tac.copy(),
            "pointcloud": pc,
            "audio_mel": mel,
            "object_poses": self._obj_pose.copy(),
            "peak_force_n": force_n,
            "variant_id": self._variant_id,
            "causal_stratum": f"variant_{self._variant_id}",
        }

    def step(self, policy_action: np.ndarray) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        act = np.asarray(policy_action, dtype=np.float32).reshape(-1)
        self._state[: act.size] = 0.5 * self._state[: act.size] + 0.5 * act
        self._step += 1
        target_goal = 0.15 * self._cue_sign
        dist = abs(float(self._state[0]) - target_goal)
        success = bool(self._step >= self.handoff_step + 4 and dist < 0.12)
        done = success or (self._step >= self.max_steps)
        progress = float(np.clip(1.0 - dist / 0.30, 0.0, 1.0))
        return self.observe(), done, {"success": success, "progress_score": progress, "goal_dist": dist}

    def close(self) -> None:
        self.closed = True
