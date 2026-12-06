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
from sensetwin.runtime.execution import WaveExecution, WaveHooks
from sensetwin.runtime.profiling import LoopProfile
from sensetwin.runs import EpisodeRecord, MetricsRecorder, RunDir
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
    profile = LoopProfile(
        env.cfg.sim.dt * env.cfg.decimation,
        device=getattr(env, "device", None),
    )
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
        # A shared controller schedule can restart only between waves.
        # Per-environment controllers may refill environments immediately.
        barrier=not resets_per_environment(controller),
    )
    state.run_loop()
    profile.interval("loop_and_reset")
    run.write_json("timing.json", profile.summary())
    return (
        state.steps,
        time.perf_counter() - start,
        state.waves,
        state.off_trial,
    )


def _initial_pads(video_sensors: dict[str, Any]) -> dict[str, Any]:
    # Pad frames describe the reset state. Read them before the first step,
    # just like the first camera frames, then read later pads after each step.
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
        execution = WaveExecution(
            self.env,
            max_steps=self.args.max_steps,
            hooks=WaveHooks(
                # Every controller's `act` takes the environment it steps — the
                # protocol, the scripted expert and a policy adapter alike — so
                # the hook is the call, not the bound method.
                action=lambda: self.controller.act(self.env),
                open_step=self._open_step,
                before_step=self._capture_step,
                after_step=self._commit_step,
                episode=self._finish_episode,
                done=lambda: self.trials.done,
            ),
        )
        result = execution.run()
        self.steps = result.steps

    def _open_step(self) -> bool:
        self._open_trials()
        self.profile.interval("loop_and_reset")
        return True

    def _open_trials(self) -> None:
        pairs = self.trials.assign(
            num_envs=self.args.num_envs,
            running=self.running,
            barrier=self.barrier,
        )
        if not pairs:
            return
        if self.waves and self.barrier:
            # The scripted expert owns one batch-wide phase schedule. Restart
            # it at the wave boundary so a new trial cannot replay the end of
            # the previous schedule.
            self.controller.reset()
        self.off_trial += open_trials(
            self.env,
            self.exporter,
            pairs,
            seed_of=self.trials.seed_of,
        )
        self.running.update(pairs)
        self.waves += 1

    def _capture_step(self, _step: int) -> tuple[dict | None, dict | None]:
        self.profile.interval("controller")
        phase = getattr(
            self.controller,
            "last_phase",
            type(self.controller).__name__,
        )
        self.profile.phase(phase)
        self.exporter.before_step(self.env)
        # Camera frames are read before the step so they describe the state
        # that row records. They are written after the step, once that row
        # has been appended to the recording.
        frames = self._read_cameras()
        self.profile.interval("camera_acquisition")
        sensed = self._read_sensed()
        self.profile.interval("sensed_acquisition")
        if self.video_sensors:
            frames = {**(frames or {}), **self.pending_pads}
        return frames, sensed

    def _commit_step(
        self,
        actions: Any,
        capture: tuple[dict | None, dict | None],
        _step_result: Any,
        _step: int,
    ) -> None:
        frames, sensed = capture
        self.profile.interval("environment_step")
        self.exporter.after_step(self.env, actions)
        if sensed is not None:
            self.recording.log_sensed(sensed)
        # A pad read can change the next physics step, so it cannot happen
        # before env.step. The result belongs to the next row, matching the
        # camera frames read before that row's step.
        self.pending_pads = _read_pads(self.video_sensors)
        if frames:
            self.recording.log_cameras(
                frames,
                env_ids=self.recording.frame_env_ids,
            )
        if self.analysis:
            # Read forces and plans after both the step and controller action:
            # the force is the resolved contact, and the plan is the action's
            # source chunk.
            self.recording.log_diagnostics(self.analysis.read())
        self.profile.interval("archive_and_diagnostics")

    def _finish_episode(
        self,
        finished: dict[str, Any],
        _step: int,
    ) -> None:
        self._finish_episodes([finished])

    def _read_cameras(self) -> dict[str, Any] | None:
        if not self.video_sensors:
            return None
        env_ids = self.recording.frame_env_ids
        return {
            view: read(sensor, env_ids=env_ids)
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
                # This episode came from an environment recycled after its
                # assigned trial closed. Drop the rows instead of counting a
                # layout the run never assigned.
                self.exporter.discard(env_id)
                self.off_trial += 1
                continue
            self._record_episode(env_id, trial, finished)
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
