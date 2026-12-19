"""Native batched execution for the 26 Sim2Real Bench tasks."""

from __future__ import annotations

from typing import Any

import torch

from sensetwin.envs.sim2real_bench.benchmark_actions import (
    _ActionsMixin,
)
from sensetwin.envs.sim2real_bench.benchmark_config import (
    benchmark_cfg,
    task_from_cfg,
)
from sensetwin.envs.sim2real_bench.benchmark_episodes import (
    _EpisodesMixin,
)
from sensetwin.envs.sim2real_bench.benchmark_lifecycle import (
    _LifecycleMixin,
)
from sensetwin.envs.sim2real_bench.benchmark_scene import (
    build_benchmark_scene,
)
from sensetwin.envs.sim2real_bench.benchmark_surfaces import (
    BenchmarkActionManager,
    BenchmarkObservationManager,
    benchmark_spec,
)
from sensetwin.envs.sim2real_bench.harness import (
    build_per_pad_force_monitors,
)
from sensetwin.envs.sim2real_bench.multimodal_sensors import (
    VisuoTactileSensor,
)
from sensetwin.sim.backends.newton_pair_force import PairNormalForce
from sensetwin.envs.sim2real_bench.benchmark_state import (
    BenchTaskContext,
    EpisodeState,
)


def _reject_audio_source(cfg: Any) -> None:
    sensors = getattr(cfg, "sensors", None)
    if getattr(sensors, "audio_source", None) is not None:
        raise ValueError(
            "BenchmarkEnv does not support SensorsCfg.audio_source; "
            "use ManagerTaskEnv for the device audio source coordinator"
        )


class BenchmarkEnv(_LifecycleMixin, _ActionsMixin, _EpisodesMixin):
    """One scene containing independently seeded Bench worlds."""

    def __init__(self, cfg: Any) -> None:
        from sensetwin.sim.preflight import preflight_launch

        _reject_audio_source(cfg)
        self.preflight = preflight_launch(cfg)
        self.cfg = cfg
        automatic_cfg = getattr(cfg.sensors, "automatic_contacts", None)
        self._automatic_contact_runtime = None
        recorder = self._configure_automatic_contacts(automatic_cfg)
        try:
            self._build(cfg)
            self._start_automatic_contacts(automatic_cfg, recorder)
        except Exception:
            if recorder is not None:
                recorder.close()
            raise

    def _configure_automatic_contacts(self, automatic_cfg):
        from .strict_audio import needs_fill

        fill = needs_fill(getattr(self.cfg, "benchmark_task", None))
        work = getattr(self.cfg, "benchmark_contact_work", False)
        if not any((fill, work, automatic_cfg is not None)):
            return None
        from sensetwin.sim.backends.newton_contact_force import configure
        from sensetwin.sim.backends.newton_contact_snapshot import (
            LatestContactRecorder,
        )

        physics = getattr(self.cfg.sim, "physics", None)
        if physics is not None:
            self.cfg.sim.physics = configure(physics)
        # Register before build_benchmark_scene fires PHYSICS_READY.
        recorder = self._recorder(LatestContactRecorder, automatic_cfg,
                                  fill, work)
        self._automatic_contact_recorder = recorder
        return recorder

    @staticmethod
    def _recorder(factory, automatic_cfg, fill, work):
        if fill:
            return factory(capture_substeps=True)
        return factory(summary_capacity=getattr(
            automatic_cfg, "summary_capacity", 4096),
            impact_run_capacity=getattr(
                automatic_cfg, "impact_run_capacity", 4096),
            capture_substeps=work or getattr(
                automatic_cfg, "capture_substeps", False),
            substep_force_capacity=getattr(
                automatic_cfg, "substep_force_capacity", 16384))

    def _start_automatic_contacts(self, automatic_cfg, recorder) -> None:
        if recorder is None:
            return
        recorder.bind_ready()
        if automatic_cfg is None:
            return
        from sensetwin.sensors.audio.automatic_contact_runtime import (
            AutomaticContactRuntime,
        )

        self._automatic_contact_runtime = AutomaticContactRuntime(
            automatic_cfg, recorder)

    def close(self) -> None:
        recorder = getattr(self, "_automatic_contact_recorder", None)
        if recorder is not None and self._automatic_contact_runtime is None:
            recorder.close()
        self._automatic_contact_recorder = None
        super().close()

    def _build(self, cfg: Any) -> None:
        self.task = task_from_cfg(cfg)
        self.device = torch.device(cfg.sim.device)
        self.num_envs = int(cfg.scene.num_envs)
        self.sim, self.scene, self.servo = build_benchmark_scene(
            self.task,
            cfg,
        )
        self.variant_id = int(cfg.benchmark_variant_id)
        self.pair_monitors = self._make_pair_monitors()
        self.visual_tactile = self._make_visual_tactile()
        self.pad_monitors = self._make_pad_monitors()
        self._last_pair_forces = {
            name: torch.zeros(self.num_envs, device=self.device)
            for name in self.pair_monitors
        }
        self._last_pad_forces = {
            name: torch.zeros(self.num_envs, device=self.device)
            for name in self.pad_monitors
        }
        state_dim, action_dim = self._dimensions()
        self.action_manager = BenchmarkActionManager(action_dim)
        self.observation_manager = BenchmarkObservationManager(
            self,
            state_dim,
        )
        self.spec = benchmark_spec(
            self.task,
            cfg,
            state_dim=state_dim,
            action_dim=action_dim,
        )
        self._episodes = [
            EpisodeState(*self._episode_state(index))
            for index in range(self.num_envs)
        ]

    @classmethod
    def from_task_id(cls, task_id: str, **kwargs: Any) -> "BenchmarkEnv":
        """Builds an environment for one registered Bench task."""
        from sensetwin.envs.sim2real_bench import all_tasks

        task = all_tasks()[task_id]
        return cls(benchmark_cfg(task, **kwargs))

    def _make_visual_tactile(self) -> VisuoTactileSensor | None:
        tactile_type = self._tactile_type()
        if tactile_type == "none":
            return None
        if not self._tactile_enabled():
            return None
        return VisuoTactileSensor(
            self.task.robot_mode,
            tactile_type=tactile_type,
            res=self.cfg.benchmark_tactile_res,
        )

    def _tactile_enabled(self) -> bool:
        enabled = getattr(self.cfg, "benchmark_tactile_enabled", None)
        if enabled is not None:
            return enabled
        return self.task.modality in ("tactile", "omni")

    def _make_pair_monitors(self) -> dict[str, PairNormalForce]:
        monitors: dict[str, PairNormalForce] = {}
        for name, first, second in self.task.contact_pairs:
            try:
                monitors[name] = PairNormalForce(
                    self.sim.physics_manager,
                    first,
                    second,
                    self.num_envs,
                    str(self.device),
                )
            except Exception:
                continue
        return monitors

    def _make_pad_monitors(self) -> dict[str, PairNormalForce]:
        if self.visual_tactile is None:
            return {}
        return build_per_pad_force_monitors(
            self.sim.physics_manager,
            self.task.robot_mode,
            self.scene.benchmark_entity_cfgs,
            str(self.device),
            num_envs=self.num_envs,
        )
