"""The control loop that steps a built environment until its trials finish."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Any

from sensetwin.envs.controllers import resets_per_environment
from sensetwin.envs.sensed import read_sensed
from sensetwin.learning.recording import RunRecorder
from sensetwin.runtime.diagnostics import Diagnostics
from sensetwin.runtime.execution import WaveExecution, WaveHooks
from sensetwin.runtime.profiling import LoopProfile
from sensetwin.runs import MetricsRecorder, RunDir
from sensetwin.runtime.runner.run_task_audio import open_run_task_audio
from sensetwin.runtime.runner.run_task_episode import (
    EpisodeFinalizer,
    report_run,
)
from sensetwin.runtime.runner.run_task_trials import open_trials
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
        audio=open_run_task_audio(env, run.path),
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
    audio: Any = None
    steps: int = 0
    waves: int = 0
    running: dict[int, int] = field(default_factory=dict)
    episodes: EpisodeFinalizer = field(init=False)

    def __post_init__(self) -> None:
        self.episodes = EpisodeFinalizer(
            controller=self.controller,
            exporter=self.exporter,
            trials=self.trials,
            recorder=self.recorder,
            run=self.run,
            args=self.args,
            audio=self.audio,
            running=self.running,
        )

    @property
    def off_trial(self) -> int:
        return self.episodes.off_trial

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
        self._restart_shared_controller()
        self.episodes.off_trial += open_trials(
            self.env,
            self.exporter,
            pairs,
            seed_of=self.trials.seed_of,
        )
        self.running.update(pairs)
        self.waves += 1
        if self.audio is not None:
            self.audio.start_episode(self.trials.seed_of(pairs[0][1]))

    def _restart_shared_controller(self) -> None:
        if self.waves and self.barrier:
            # The scripted expert owns one batch-wide phase schedule. Restart
            # it at the wave boundary so a new trial cannot replay the end of
            # the previous schedule.
            self.controller.reset()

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
        if self.audio is not None:
            self.audio.capture_step()
        self.exporter.after_step(self.env, actions)
        self._record_step(frames, sensed)
        self.profile.interval("archive_and_diagnostics")

    def _record_step(
        self,
        frames: dict[str, Any] | None,
        sensed: dict[str, Any] | None,
    ) -> None:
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
        self._record_diagnostics()

    def _record_diagnostics(self) -> None:
        if self.analysis:
            # Read forces and plans after both the step and controller action:
            # the force is the resolved contact, and the plan is the action's
            # source chunk.
            self.recording.log_diagnostics(self.analysis.read())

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
        self.episodes.finish_episodes(finished_episodes)


def _read_pads(video_sensors: dict[str, Any]) -> dict[str, Any]:
    return {
        view: read(sensor)
        for view, (read, sensor, kind) in video_sensors.items()
        if kind != "camera"
    }


__all__ = ["report_run", "run_waves"]
