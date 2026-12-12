"""Finalize finished run-task episodes into recordings, metrics, and reports."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any

from sensetwin.runs import EpisodeRecord, MetricsRecorder, RunDir
from sensetwin.runtime.runner.run_task_trials import trial_line
from sensetwin.runtime.trials import TrialPlan


@dataclass
class EpisodeFinalizer:
    """Close assigned episodes and publish their metrics in hook order."""

    controller: Any
    exporter: Any
    trials: TrialPlan
    recorder: MetricsRecorder
    run: RunDir
    args: Any
    audio: Any = None
    running: dict[int, int] = field(default_factory=dict)
    off_trial: int = 0

    def finish_episodes(self, finished_episodes: list[dict[str, Any]]) -> None:
        """Finalize drained episodes, then invalidate reset policy state."""
        finished_ids: list[int] = []
        for finished in finished_episodes:
            env_id = int(finished.pop("env_id"))
            finished_ids.append(env_id)
            trial = self.running.pop(env_id, None)
            if trial is None:
                # This episode came from an environment recycled after its
                # assigned trial closed. Drop the rows instead of counting a
                # layout the run never assigned.
                self.exporter.discard(env_id)
                self.off_trial += 1
                continue
            self._finish_trial(env_id, trial, finished)
        self._reset_finished(finished_ids)

    def _finish_trial(
        self,
        env_id: int,
        trial: int,
        finished: dict[str, Any],
    ) -> None:
        if self.audio is not None:
            self.audio.finish_episode(int(finished["steps"]))
        self._record_episode(env_id, trial, finished)

    def _reset_finished(self, finished_ids: list[int]) -> None:
        if finished_ids and getattr(
            self.controller,
            "resets_per_environment",
            False,
        ):
            # A cached policy chunk is invalid for environments reset inside
            # this vectorized step. Shared-schedule controllers keep their
            # state and reset only at a wave boundary.
            self.controller.reset(finished_ids)

    def _record_episode(
        self,
        env_id: int,
        trial: int,
        finished: dict[str, Any],
    ) -> None:
        episode = self.exporter.close(
            env_id,
            success=bool(finished["success"]),
            extra=self._episode_extra(trial, finished),
        )
        expected = int(finished["steps"])
        # The physics counter and archive length are independent. A mismatch
        # is a recording defect, not rounding, so surface it immediately.
        if episode is not None and episode.length != expected:
            self._warn_length(env_id, episode.length, expected)
        record = EpisodeRecord(
            env_id=env_id,
            episode=self.recorder.next_episode_index(env_id),
            extra={"trial": trial, "seed": self.trials.seed_of(trial)},
            **finished,
        )
        self.recorder.add(record)
        self.run.append_metrics(record.to_json_dict())
        self.trials.report(trial, record.success)
        self._report_episode(record, trial)

    def _episode_extra(
        self,
        trial: int,
        finished: dict[str, Any],
    ) -> dict[str, Any]:
        # `success` is omitted because the recording counts that field itself.
        # `terminated` distinguishes early termination from timeout, which is
        # needed later to distinguish failed episodes from errors.
        return {
            "steps": int(finished["steps"]),
            "total_return": float(finished["total_return"]),
            "first_success_step": int(finished["first_success_step"]),
            "terminated": bool(finished["terminated"]),
            "truncated": bool(finished["truncated"]),
            "trial": trial,
            "seed": self.trials.seed_of(trial),
        }

    def _warn_length(self, env_id: int, recorded: int, expected: int) -> None:
        print(
            f"[run] WARNING: env {env_id} recorded {recorded} steps but "
            f"the episode counted {expected}; the recording and the physics "
            "disagree about this episode",
            file=sys.stderr,
        )

    def _report_episode(self, record: EpisodeRecord, trial: int) -> None:
        every = max(1, self.args.print_every)
        if len(self.recorder.records) % every:
            return
        print(
            f"[run] episode {len(self.recorder.records):4d} "
            f"env={record.env_id:3d} steps={record.steps:4d} "
            f"return={record.total_return:9.3f} success={record.success} "
            f"seed={self.trials.seed_of(trial)} trial={trial}"
        )


def report_run(
    recorder: MetricsRecorder,
    steps: int,
    elapsed: float,
    controller_name: str,
    task_id: str,
    trials: TrialPlan,
    waves: int,
    off_trial: int,
    run: RunDir,
) -> None:
    """Write and print the final run summary."""
    summary = recorder.summary()
    payload = summary.to_json_dict()
    payload.update(_summary_payload(steps, elapsed, controller_name, task_id))
    payload.update(
        {
            "complete": trials.complete,
            "trials": trials.summary(),
            "waves": waves,
            "off_trial_episodes": off_trial,
        }
    )
    run.close(payload)
    rate = payload["steps_per_s"]
    print(f"[run] {steps} steps in {elapsed:.1f}s ({rate} steps/s)")
    print(f"[run] {summary.format_line()}")
    print(f"[run] {trial_line(trials, waves=waves, off_trial=off_trial)}")


def _summary_payload(
    steps: int,
    elapsed: float,
    controller_name: str,
    task_id: str,
) -> dict[str, Any]:
    return {
        "steps": steps,
        "wall_s": round(elapsed, 3),
        "steps_per_s": round(steps / elapsed, 2) if elapsed > 0 else None,
        "controller": controller_name,
        "task_id": task_id,
    }


__all__ = ["EpisodeFinalizer", "report_run"]
