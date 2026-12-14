"""Outer collection loop around the shared wave engine."""

from __future__ import annotations

from dataclasses import dataclass, field

from scripts.collect_setup import CollectionSetup
from scripts.collect_wave import CollectionSession
from sensetwin.runtime.trial_reset import reset_trials


@dataclass(slots=True)
class CollectionRun:
    """Runs barrier-aligned waves until enough episodes are collected."""

    setup: CollectionSetup
    session: CollectionSession
    wave_index: int = 0
    max_waves: int = field(init=False)

    def __post_init__(self) -> None:
        waves = (
            self.setup.target_eps + self.setup.num_envs - 1
        ) // self.setup.num_envs
        self.max_waves = max(3, waves + 2)

    def collect(self) -> CollectionSession:
        """Collects the requested number of episodes."""
        while self._needs_wave():
            if not self._run_wave():
                break
        return self.session

    def _needs_wave(self) -> bool:
        return (
            len(self.session.collected_episodes)
            < self.setup.target_eps
            and not self.setup.trial_plan.done
            and self.wave_index < self.max_waves
        )

    def _run_wave(self) -> bool:
        pairs = self.setup.trial_plan.assign(
            num_envs=self.setup.num_envs,
            running={},
            barrier=True,
        )
        if not pairs:
            return False
        self._reset_wave(pairs)
        self.session.wave(pairs, self.wave_index).run()
        self._save_driver()
        self.wave_index += 1
        return True

    def _reset_wave(self, pairs: tuple[tuple[int, int], ...]) -> None:
        setup = self.setup
        reset_trials(
            setup.env,
            pairs,
            seed_of=setup.trial_plan.seed_of,
            exporter=setup.ep_recorder,
        )
        for stale in setup.env.drain_episodes():
            setup.ep_recorder.discard(int(stale["env_id"]))
        setup.controller.reset()
        if self._has_audio():
            sensor = self._audio_sensor()
            sensor.reset_traces()
            sensor.set_trace_intent(
                self._should_save_driver(),
                env_mask=[env == 0 for env in range(setup.num_envs)],
            )
        self._start_audio(pairs)

    def _start_audio(self, pairs: tuple[tuple[int, int], ...]) -> None:
        audio = getattr(self.setup, "audio_capture", None)
        if self.wave_index != 0 or audio is None:
            return
        trial = next(
            (trial for env, trial in pairs if env == 0),
            None,
        )
        if trial is not None:
            audio.start_episode(self.setup.trial_plan.seed_of(trial))

    def _save_driver(self) -> None:
        self._save_automatic_contacts()
        if not self._should_save_driver():
            return
        sensor = self._audio_sensor()
        try:
            sensor.save_contact_driver(
                self.setup.paths.audio / "contact_driver.npz",
                env=0,
                task_id=str(self.setup.args.task),
                duration_s=max(
                    len(self.session.ep0_scene_frames) / self.setup.fps,
                    0.2,
                ),
            )
            self.session.ep0_driver_saved = True
        finally:
            sensor.set_trace_intent(False)

    def _save_automatic_contacts(self) -> None:
        if getattr(self.setup, "audio_capture", None) is not None:
            return
        enabled = (
            getattr(self.setup.cfg.sensors, "automatic_contacts", None)
            is not None
            and self.wave_index == 0
        )
        if enabled:
            self.setup.env.save_automatic_contacts(
                self.setup.paths.audio / "automatic_contacts.npz")

    def _should_save_driver(self) -> bool:
        return (
            self.wave_index == 0
            and not self.session.ep0_driver_saved
            and self._has_audio()
        )

    def _has_audio(self) -> bool:
        args = self.setup.args
        return (
            not args.no_audio
            and "mic" in self.setup.cfg.sensors.audio_observe
        )

    def _audio_sensor(self) -> object:
        from sensetwin.sensors.audio.audio_sensor import audio_entity_name

        return self.setup.env.scene[audio_entity_name("mic")]


def start_collection(setup: CollectionSetup) -> CollectionSession:
    """Creates persistent collection state for all waves."""
    return CollectionSession(
        args=setup.args,
        env=setup.env,
        cfg=setup.cfg,
        specs=setup.specs,
        ep_recorder=setup.ep_recorder,
        controller=setup.controller,
        trial_plan=setup.trial_plan,
        num_envs=setup.num_envs,
        target_eps=setup.target_eps,
        started_at=setup.started_at,
        audio_capture=getattr(setup, "audio_capture", None),
    )


def run_collection(setup: CollectionSetup) -> CollectionSession:
    """Runs collection and returns the adaptive episode buffers."""
    return CollectionRun(setup, start_collection(setup)).collect()
