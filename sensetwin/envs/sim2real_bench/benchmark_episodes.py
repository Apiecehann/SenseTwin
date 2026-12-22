"""Episode completion and success records for native Bench environments."""

from __future__ import annotations

from typing import Any

import torch

from sensetwin.envs.sim2real_bench.benchmark_state import EpisodeState

from .task_pose import scoring_poses


class _EpisodesMixin:
    """Latches each environment's first success and drains it once."""

    def _finish_successes(self, rewards: torch.Tensor | None = None) -> None:
        values = _reward_rows(rewards, len(self._episodes))
        with scoring_poses():
            for env_id, state in enumerate(self._episodes):
                self._finish_one(env_id, state, float(values[env_id]))

    def _finish_one(
        self,
        env_id: int,
        state: EpisodeState,
        reward: float,
    ) -> None:
        if not state.active:
            return
        success, metrics = self.check_episode(env_id)
        state.steps += 1
        state.total_return += reward
        if success:
            state.active = False
            state.first_success_step = state.steps - 1
            state.event = self._event(env_id, state, metrics)

    def _event(
        self,
        env_id: int,
        state: EpisodeState,
        metrics: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "env_id": int(env_id),
            "steps": int(state.steps),
            "total_return": float(state.total_return),
            "success": True,
            "first_success_step": int(state.first_success_step),
            "terminated": True,
            "truncated": False,
            "metrics": metrics,
        }


def _reward_rows(rewards, count):
    if rewards is None:
        return (0.0,) * count
    return rewards.tolist() if count > 1 else rewards
