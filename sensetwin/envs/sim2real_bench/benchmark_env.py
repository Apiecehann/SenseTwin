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


class BenchmarkEnv(_LifecycleMixin, _ActionsMixin, _EpisodesMixin):
    """One scene containing independently seeded Bench worlds."""

    def __init__(self, cfg: Any) -> None:
        from sensetwin.sim.preflight import preflight_launch

        self.preflight = preflight_launch(cfg)
        self.cfg = cfg
        self.task = task_from_cfg(cfg)
        self.device = torch.device(cfg.sim.device)
        self.num_envs = int(cfg.scene.num_envs)
        self.sim, self.scene, self.servo = build_benchmark_scene(
            self.task,
            cfg,
        )
        self.variant_id = int(
            cfg.benchmark_variant_id
        )
        self.pair_monitors = self._make_pair_monitors()
        self.visual_tactile = self._make_visual_tactile()
        self.pad_monitors = self._make_pad_monitors()
        self.jaw_monitors = self._make_jaw_monitors()
        self._last_pair_forces = {
            name: torch.zeros(self.num_envs, device=self.device)
            for name in self.pair_monitors
        }
        self._last_pad_forces = {
            name: torch.zeros(self.num_envs, device=self.device)
            for name in self.pad_monitors
        }
        self._last_jaw_forces_6d = torch.zeros(
            (self.num_envs, 6),
            device=self.device,
            dtype=torch.float32,
        )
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
        enabled = getattr(
            self.cfg, "benchmark_tactile_enabled", None
        )
        if enabled is None:
            enabled = self.task.modality in ("tactile", "omni")
        if not enabled:
            return None
        return VisuoTactileSensor(
            self.task.robot_mode,
            tactile_type=tactile_type,
            res=self.cfg.benchmark_tactile_res,
        )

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

    def _make_jaw_monitors(self) -> dict[str, PairNormalForce]:
        if self.pad_monitors:
            return dict(self.pad_monitors)
        try:
            return build_per_pad_force_monitors(
                self.sim.physics_manager,
                self.task.robot_mode,
                self.scene.benchmark_entity_cfgs,
                str(self.device),
                num_envs=self.num_envs,
            )
        except Exception:
            return {}
