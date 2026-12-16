"""Task state and physical outcome checks for the simulator."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch

from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    MEL_SILENCE_LOG10,
)


def _flag_to_bool(flag: Any) -> bool:
    """Normalizes scalar Python bools, NumPy arrays/scalars, and 0D/1D PyTorch tensors to Python `bool`."""
    if isinstance(flag, torch.Tensor):
        return bool(flag.reshape(-1)[0].item()) if flag.numel() > 0 else False
    if isinstance(flag, np.ndarray):
        return bool(flag.reshape(-1)[0]) if flag.size > 0 else False
    return bool(flag)


def _tensor_or_array_to_np(val: Any) -> np.ndarray:
    if hasattr(val, "torch"):
        return val.torch.detach().cpu().numpy()
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    if hasattr(val, "warp") and hasattr(val.warp, "numpy"):
        return np.asarray(val.warp.numpy())
    if hasattr(val, "numpy"):
        return np.asarray(val.numpy())
    return np.asarray(val)


class TaskPhysicsMonitor:
    """Aggregate generic signals. Each current engine owns success and dynamics."""

    def __init__(self, task_id: str) -> None:
        self.task_id = str(task_id)
        self.peak_force_n = 0.0
        self.impulse_events = 0
        self.stages_reached = {"reset"}

    def install_and_init(self, env: Any) -> Any | None:
        if hasattr(env, "install_task_physics"):
            return env.install_task_physics()
        return None

    def update_live_policy_physics(self, raw_env, poses_map, policy_state, peak_pair):
        if hasattr(raw_env, "update_policy_physics"):
            raw_env.update_policy_physics(poses_map, policy_state, peak_pair)

    def evaluate_policy_mode_override(self, raw_env, native_ok, native_metrics, policy_state):
        return bool(native_ok), dict(native_metrics or {})

    def observe_policy_step(self, env: Any, step_idx: int, obs_packet: Mapping[str, Any]) -> None:
        force_n = float(obs_packet.get("peak_force_n", 0.0))
        self.peak_force_n = max(self.peak_force_n, force_n)
        if force_n > 0.5:
            self.stages_reached.add("contact")

        mel = obs_packet.get("audio_mel")
        if mel is not None:
            mel_arr = np.asarray(mel, dtype=np.float32)
            if float((mel_arr - MEL_SILENCE_LOG10).max(initial=0.0)) > 1.5:
                self.impulse_events += 1
                self.stages_reached.add("acoustic_event")
        if force_n > 2.0:
            self.stages_reached.add("firm_engagement")

        if hasattr(env, "on_policy_physics_step"):
            env.on_policy_physics_step(step_idx, obs_packet, self)

    def compute_progress_score(self, success: bool, env_metrics: Mapping[str, Any]) -> float:
        if success:
            return 1.0
        if "progress_score" in env_metrics:
            return float(np.clip(env_metrics["progress_score"], 0.0, 1.0))
        score = 0.10
        if "contact" in self.stages_reached:
            score += 0.30
        if "acoustic_event" in self.stages_reached or "firm_engagement" in self.stages_reached:
            score += 0.30
        return float(min(0.85, score))
