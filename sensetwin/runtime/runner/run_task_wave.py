"""The control loop that steps a built environment until its trials finish."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from typing import Any

from sensetwin.envs.controllers import resets_per_environment
from sensetwin.envs.sensed import read_sensed
from sensetwin.learning.recording import RunRecorder
from sensetwin.runtime.diagnostics import Diagnostics
from sensetwin.runtime.profiling import LoopProfile
from sensetwin.runtime.runlog import EpisodeRecord, MetricsRecorder, RunDir
from sensetwin.runtime.runner.run_task_trials import open_trials, trial_line
from sensetwin.runtime.trials import TrialPlan


def run_waves(
    controller: Any,
    args: argparse.Namespace,
    trials: TrialPlan,
    env: Any,
    exporter: Any,
    video_sensors: dict[str, Any],
    recording: RunRecorder,
    analysis: Diagnostics,
    recorder: MetricsRecorder,
    run: RunDir,
) -> tuple[int, float, int, int]:
    """Run every open trial and return step, time, wave and discarded counts."""
    start = time.perf_counter()
    profile = LoopProfile(env.cfg.sim.dt * env.cfg.decimation)
    state = _WaveState(
        controller=controller,
        args=args,
        trials=trials,
        env=env,
        exporter=exporter,
        video_sensors=video_sensors,
        recording=recording,
        analysis=analysis,
        recorder=recorder,
        run=run,
        profile=profile,
        pending_pads=_initial_pads(video_sensors),
        barrier=not resets_per_environment(controller),
    )
    state.run_loop()
    profile.interval("loop_and_reset")
    run.write_json("timing.json", profile.summary())
    return state.steps, time.perf_counter() - start, state.waves, state.off_trial


def _initial_pads(video_sensors: dict[str, Any]) -> dict[str, Any]:
    return {
        view: read(sensor)
        for view, (read, sensor, kind) in video_sensors.items()
        if kind != "camera"
    }


@dataclass
class _WaveState:
    controller: Any
    args: argparse.Namespace
    trials: TrialPlan
    env: Any
    exporter: Any
    video_sensors: dict[str, Any]
    recording: RunRecorder
    analysis: Diagnostics
    recorder: MetricsRecorder
    run: RunDir
    profile: LoopProfile
    pending_pads: dict[str, Any]
    barrier: bool
    steps: int = 0
    off_trial: int = 0
    waves: int = 0
    running: dict[int, int] = field(default_factory=dict)

    def run_loop(self) -> None:
        """Step until the plan completes or the hard step limit is reached."""
        while self.steps < self.args.max_steps and not self.trials.done:
            self._open_trials()
            self.profile.interval("loop_and_reset")
            finished = self._step_once()
            self._finish_episodes(finished)

    def _open_trials(self) -> None:
        pairs = self.trials.assign(
            num_envs=self.args.num_envs,
            running=self.running,
            barrier=self.barrier,
        )
        if not pairs:
            return
        if self.waves and self.barrier:
            self.controller.reset()
        self.off_trial += open_trials(
            self.env,
            self.exporter,
            pairs,
            seed_of=self.trials.seed_of,
        )
        self.running.update(pairs)
        self.waves += 1

    def _step_once(self) -> list[dict[str, Any]]:
        actions = self.controller.act(self.env)
        self.profile.interval("controller")
        self.profile.phase(
            getattr(self.controller, "last_phase", type(self.controller).__name__)
        )
        self.exporter.before_step(self.env)
        frames = self._read_cameras()
        sensed = self._read_sensed()
        self.profile.interval("input_acquisition")
        if self.video_sensors:
            frames = {**(frames or {}), **self.pending_pads}
        self.env.step(actions)
        self.profile.interval("environment_step")
        self.exporter.after_step(self.env, actions)
        if sensed is not None:
            self.recording.log_sensed(sensed)
        self.pending_pads = _read_pads(self.video_sensors)
        if frames:
            self.recording.log_cameras(frames)
        if self.analysis:
            self.recording.log_diagnostics(self.analysis.read())
        self.profile.interval("archive_and_diagnostics")
        self.steps += 1
        return self.env.drain_episodes()

    def _read_cameras(self) -> dict[str, Any] | None:
        if not self.video_sensors:
            return None
        return {
            view: read(sensor)
            for view, (read, sensor, kind) in self.video_sensors.items()
            if kind == "camera"
        }

    def _read_sensed(self) -> dict[str, Any] | None:
        sensors = self.recording.schema.sensors
        return read_sensed(self.env, sensors) if sensors else None

    def _finish_episodes(self, finished_episodes: list[dict[str, Any]]) -> None:
        finished_ids: list[int] = []
        for finished in finished_episodes:
            env_id = int(finished.pop("env_id"))
            finished_ids.append(env_id)
            trial = self.running.pop(env_id, None)
            if trial is None:
                self.exporter.discard(env_id)
                self.off_trial += 1
                continue
            self._record_episode(env_id, trial, finished)
        if finished_ids and getattr(
            self.controller,
            "resets_per_environment",
            False,
        ):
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


def _read_pads(video_sensors: dict[str, Any]) -> dict[str, Any]:
    return {
        view: read(sensor)
        for view, (read, sensor, kind) in video_sensors.items()
        if kind != "camera"
    }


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


__all__ = ["report_run", "run_waves"]
