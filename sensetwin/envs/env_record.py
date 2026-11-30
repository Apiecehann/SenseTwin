"""The per-episode record the environment hands the logger, and the evaluation read off the same counters.

:meth:`_EpisodeRecord._record_episodes` is taken **before** the upstream reset chain, because that is the last moment
the success latch, the step counter and the episode return still describe the episode that just ended; a record is a
plain dictionary so that the environment stays free of any dependency on the logger.
"""

from __future__ import annotations

from typing import Any

import torch


class _EpisodeRecord:
    def _record_episodes(self, ids: torch.Tensor) -> None:
        """Appends one record per reset environment to :attr:`episode_log`.

        Records are plain dictionaries so that the environment stays free of any dependency on the logger.

        Args:
            ids: Environments being reset.
        """
        if ids.numel() == 0 or not hasattr(self, "_first_success_torch"):
            return
        first_success = self._first_success_torch[ids]
        steps = self._step_count_torch[ids]
        returns = self._episode_return_torch[ids]
        terminated = self._flag_at("reset_terminated", ids)
        truncated = self._flag_at("reset_time_outs", ids)
        for row, env_id in enumerate(ids.tolist()):
            if int(steps[row]) == 0:
                continue  # the initial reset of a freshly built scene is not a finished episode
            self.episode_log.append(
                {
                    "env_id": int(env_id),
                    "steps": int(steps[row]),
                    "total_return": float(returns[row]),
                    "success": bool(first_success[row] >= 0),
                    "first_success_step": int(first_success[row]),
                    "terminated": bool(terminated[row]) if terminated is not None else False,
                    "truncated": bool(truncated[row]) if truncated is not None else False,
                }
            )
        self._episode_return_torch[ids] = 0.0

    def _flag_at(self, attribute: str, ids: torch.Tensor) -> list[bool] | None:
        """Reads a boolean per-environment buffer at *ids*, tolerating its absence.

        Args:
            attribute: Attribute name on the environment (set by the upstream step loop).
            ids: Environments to read.

        Returns:
            A list of Python booleans, or ``None`` when the buffer is unavailable.
        """
        flags = getattr(self, attribute, None)
        if flags is None:
            return None
        tensor = flags if isinstance(flags, torch.Tensor) else torch.as_tensor(flags, device=self.device)
        return [bool(v) for v in tensor.reshape(-1)[ids].to(torch.bool).tolist()]

    def drain_episodes(self) -> list[dict[str, Any]]:
        """Returns the finished-episode records and clears the buffer.

        Returns:
            The records appended since the last drain.
        """
        drained, self.episode_log = self.episode_log, []
        return drained

    # ------------------------------------------------------------------ evaluation

    def evaluate_task(self) -> Any:
        """Aggregates the success latch into an evaluation result.

        Returns:
            The evaluation result (see :meth:`tasks.env.TaskEnv.evaluate_rollout`).
        """
        return self.evaluate_rollout()
