"""Closed-loop evaluation waves using the shared execution engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from scripts.eval_setup import EvaluationSetup
from sensetwin.runtime.execution import WaveExecution, WaveHooks
from sensetwin.runtime.trial_reset import reset_trials
from sensetwin.runtime.trials import TrialPlan


@dataclass(slots=True)
class EvaluationRun:
    """Runs held-out trial waves and accumulates their results."""

    setup: EvaluationSetup
    trial_plan: TrialPlan = field(init=False)
    trials: list[dict[str, Any]] = field(default_factory=list)
    rollout_frames: list[np.ndarray] = field(default_factory=list)
    wave_index: int = 0

    def __post_init__(self) -> None:
        self.trial_plan = TrialPlan(
            int(self.setup.args.seed),
            trials=int(self.setup.args.episodes),
        )

    def run(self) -> None:
        """Runs waves until the trial plan has completed."""
        while not self.trial_plan.done:
            if not self._run_wave():
                break

    def _run_wave(self) -> bool:
        pairs = self.trial_plan.assign(
            num_envs=self.setup.cfg.scene.num_envs,
            running={},
            barrier=True,
        )
        if not pairs:
            return False
        EvaluationWave(
            setup=self.setup,
            state=self,
            pairs=pairs,
        ).run()
        self.wave_index += 1
        return True


@dataclass(slots=True)
class EvaluationWave:
    """One barrier-aligned evaluation wave."""

    setup: EvaluationSetup
    state: EvaluationRun
    pairs: tuple[tuple[int, int], ...]
    assignments: dict[int, tuple[int, int]] = field(init=False)
    active: list[bool] = field(init=False)
    returns: list[float] = field(init=False)

    def __post_init__(self) -> None:
        num_envs = self.setup.cfg.scene.num_envs
        self.assignments = {
            env_id: (trial, self.state.trial_plan.seed_of(trial))
            for env_id, trial in self.pairs
        }
        self.active = [
            env_id in self.assignments for env_id in range(num_envs)
        ]
        self.returns = [0.0] * num_envs

    def run(self) -> None:
        """Executes one wave and reports trials left open at the limit."""
        self._reset()
        WaveExecution(
            self.setup.env,
            max_steps=int(self.setup.args.max_steps),
            hooks=WaveHooks(
                action=lambda: self.setup.controller.act(self.setup.env),
                before_step=self._capture,
                after_step=self._update_reward,
                episode=self._finish_episode,
                done=lambda: not any(self.active),
            ),
        ).run()
        self._report_timeouts()

    def _reset(self) -> None:
        setup = self.setup
        reset_trials(
            setup.env,
            self.pairs,
            seed_of=self.state.trial_plan.seed_of,
        )
        setup.env.drain_episodes()
        setup.controller.reset()
        if self._has_audio():
            sensor = self._audio_sensor()
            sensor.reset_traces()
            sensor.set_trace_intent(False)

    def _capture(self, _step: int) -> None:
        if not self._capture_episode_zero():
            return
        from sensetwin.sensors.vision.camera import camera_entity_name
        from sensetwin.sensors.vision.camera_sample import (
            frames_from_sensor,
        )

        rgb_one, _ = frames_from_sensor(
            self.setup.env.scene[camera_entity_name("scene")],
            env_ids=(0,),
        )
        frame = rgb_one[0]
        if frame.dtype != np.uint8:
            frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
        self.state.rollout_frames.append(frame[..., :3].copy())

    def _update_reward(
        self,
        _action: Any,
        _capture: Any,
        step_result: Any,
        _step: int,
    ) -> None:
        values = _reward_values(step_result[1])
        self._add_returns(values)

    def _add_returns(self, values: np.ndarray) -> None:
        for env_id, active in enumerate(self.active):
            if active:
                self.returns[env_id] += float(values[env_id])

    def _finish_episode(
        self,
        finished: dict[str, Any],
        step: int,
    ) -> None:
        env_id = int(finished["env_id"])
        if not self.active[env_id]:
            return
        self.active[env_id] = False
        trial, trial_seed = self.assignments[env_id]
        success = bool(finished.get("success", False))
        self.state.trial_plan.report(trial, success)
        self._record_trial(
            trial,
            trial_seed,
            env_id,
            success,
            int(finished.get("steps", step + 1)),
            float(finished.get("total_return", self.returns[env_id])),
        )

    def _report_timeouts(self) -> None:
        for env_id, active in enumerate(self.active):
            if not active:
                continue
            trial, trial_seed = self.assignments[env_id]
            self.state.trial_plan.report(trial, False)
            self._record_trial(
                trial,
                trial_seed,
                env_id,
                False,
                int(self.setup.args.max_steps),
                self.returns[env_id],
            )

    def _record_trial(
        self,
        trial: int,
        trial_seed: int,
        env_id: int,
        success: bool,
        steps: int,
        episode_return: float,
    ) -> None:
        if len(self.state.trials) >= int(self.setup.args.episodes):
            return
        self.state.trials.append(
            {
                "trial": trial,
                "wave": self.state.wave_index,
                "env_id": env_id,
                "seed": trial_seed,
                "success": success,
                "steps": steps,
                "return": round(episode_return, 3),
            }
        )

    def _capture_episode_zero(self) -> bool:
        return self.state.wave_index == 0 and self.active[0]

    def _has_audio(self) -> bool:
        return "mic" in self.setup.cfg.sensors.audio_observe

    def _audio_sensor(self) -> object:
        from sensetwin.sensors.audio.audio_sensor import audio_entity_name

        return self.setup.env.scene[audio_entity_name("mic")]


def evaluate_rollouts(setup: EvaluationSetup) -> EvaluationRun:
    """Runs all held-out evaluation trials."""
    state = EvaluationRun(setup)
    state.run()
    return state


def _reward_values(rewards: Any) -> np.ndarray:
    if hasattr(rewards, "detach"):
        return rewards.detach().cpu().numpy()
    return np.asarray(rewards)
