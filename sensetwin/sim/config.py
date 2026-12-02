"""Process-level simulation configuration.

One process owns one live simulation, so device, width, seed, capture,
viewer, and physics resolution belong here rather than on a task.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from sensetwin.sim.backends import configclass

__all__ = [
    "DEFAULT_PHYSICS_PRESET",
    "PHYSICS_PRESETS",
    "InstanceCfg",
    "InstanceSpecError",
    "PhysicsPreset",
]

DEFAULT_PHYSICS_PRESET: str = "precise"
"""The preset used when a run names none."""


@dataclass(frozen=True, slots=True)
class PhysicsPreset:
    """A named contact pitch and solver step at a fixed control rate."""

    name: str
    physics_hz: float
    solver_us: float
    control_hz: float = 30.0

    @property
    def physics_dt(self) -> float:
        """Physics timestep [s]."""
        return 1.0 / self.physics_hz

    @property
    def solver_dt(self) -> float:
        """Integrator timestep [s]."""
        return self.solver_us * 1e-6

    @property
    def num_substeps(self) -> int:
        """Solver sub-steps per physics step."""
        return max(1, round(self.physics_dt / self.solver_dt))

    @property
    def decimation(self) -> int:
        """Physics steps per control step."""
        return max(1, round(self.physics_hz / self.control_hz))

    @property
    def control_dt(self) -> float:
        """Control period [s]."""
        return self.physics_dt * self.decimation

    @property
    def collision_hz(self) -> float:
        """Contact-manifold rebuild rate [Hz]."""
        return self.physics_hz

    @property
    def solver_steps_per_control(self) -> int:
        """Solver steps inside one control step."""
        return self.decimation * self.num_substeps

    @property
    def collisions_per_control(self) -> int:
        """Collision rebuilds inside one control step."""
        return self.decimation

    def samples_per_period(self, contact_hz: float) -> float:
        """Returns physics samples per contact period."""
        return self.physics_hz / contact_hz


PHYSICS_PRESETS: dict[str, PhysicsPreset] = {
    "precise": PhysicsPreset(
        name="precise",
        physics_hz=600.0,
        solver_us=166.7,
    ),
    "approximate": PhysicsPreset(
        name="approximate",
        physics_hz=300.0,
        solver_us=166.7,
    ),
}
"""The two shipped resolutions; see ``docs/sim/physics.md``."""


class InstanceSpecError(RuntimeError):
    """Raised when an instance cannot honor what a task slot asked for."""

    def __init__(
        self,
        violations: tuple[str, ...] | list[str],
        *,
        context: str = "",
    ):
        self.violations = tuple(violations)
        head = f"{context}: " if context else ""
        detail = "; ".join(self.violations)
        super().__init__(
            head + "the instance does not satisfy " + detail
        )


@configclass
class InstanceCfg:
    """The simulation settings owned by one process and shared by a wave."""

    device: str = "cuda:0"
    num_envs: int = 1
    physics_preset: str = DEFAULT_PHYSICS_PRESET
    cuda_graph: bool = True
    seed: int = 7
    viewer: str = "none"
    viewer_envs: int = 1
    viewer_port: int | None = None
    viewer_record_to: str | None = None

    def preset(self) -> PhysicsPreset:
        """Returns the named physics preset."""
        preset = PHYSICS_PRESETS.get(self.physics_preset)
        if preset is None:
            choices = sorted(PHYSICS_PRESETS)
            raise InstanceSpecError(
                [f"physics_preset={self.physics_preset!r} "
                 f"is not one of {choices}"],
                context="instance",
            )
        return preset

    def violations(
        self,
        requirements: Mapping[str, Any],
        *,
        preset: PhysicsPreset | None = None,
    ) -> tuple[str, ...]:
        """Returns every way the preset misses a slot requirement."""
        resolved = preset if preset is not None else self.preset()
        found: list[str] = []
        for slot, requirement in requirements.items():
            found.extend(_requirement_violations(slot, requirement, resolved))
        return tuple(found)

    def verify(
        self,
        requirements: Mapping[str, Any],
        *,
        context: str = "instance",
        preset: PhysicsPreset | None = None,
    ) -> None:
        """Raises unless every slot requirement is met."""
        found = self.violations(requirements, preset=preset)
        if found:
            raise InstanceSpecError(found, context=context)

    def apply(
        self,
        cfg: Any,
        *,
        num_envs: int | None = None,
        visualizer_cfg_factory: Callable[..., Any] | None = None,
    ) -> Any:
        """Writes every process-level setting onto a task config."""
        resolved = self.preset()
        cfg.sim.dt = resolved.physics_dt
        cfg.decimation = int(resolved.decimation)
        cfg.sim.physics.num_substeps = int(resolved.num_substeps)
        cfg.sim.device = self.device
        cfg.sim.physics.use_cuda_graph = bool(self.cuda_graph)
        width = self.num_envs if num_envs is None else num_envs
        cfg.scene.num_envs = int(width)
        cfg.seed = int(self.seed)
        if self.viewer != "none" and visualizer_cfg_factory is not None:
            cfg.sim.visualizer_cfgs = [
                visualizer_cfg_factory(
                    self.viewer,
                    visible_envs=self.viewer_envs,
                    port=self.viewer_port,
                    record_to_rrd=self.viewer_record_to,
                )
            ]
        configure_success = getattr(cfg, "configure_success", None)
        if configure_success is not None:
            configure_success()
        return cfg

    def as_dict(self) -> dict[str, Any]:
        """Returns the instance configuration as serializable data."""
        from sensetwin.sim.backends import class_to_dict

        return class_to_dict(self)


def _requirement_violations(
    slot: str,
    requirement: Any,
    preset: PhysicsPreset,
) -> list[str]:
    found: list[str] = []
    want_hz = getattr(requirement, "control_hz", None)
    if want_hz is not None:
        if abs(float(want_hz) - preset.control_hz) > 1e-9:
            found.append(
                f"slot {slot!r} needs a {float(want_hz):g} Hz "
                f"control rate, and preset {preset.name!r} holds "
                f"{preset.control_hz:g} Hz"
            )
    contact_hz = float(getattr(requirement, "contact_hz", 0.0) or 0.0)
    min_samples = float(
        getattr(requirement, "min_contact_samples", 0.0) or 0.0
    )
    if contact_hz > 0.0 and min_samples > 0.0:
        samples = preset.samples_per_period(contact_hz)
        if samples + 1e-9 < min_samples:
            found.append(
                f"slot {slot!r} needs {min_samples:g} samples per "
                f"period of a {contact_hz:g} Hz contact, and preset "
                f"{preset.name!r} gives {samples:.2f} "
                f"({preset.physics_hz:g} Hz physics)"
            )
    max_us = getattr(requirement, "max_solver_us", None)
    if max_us is not None:
        if preset.solver_us > float(max_us) + 1e-9:
            found.append(
                f"slot {slot!r} needs a solver step of at most "
                f"{float(max_us):g} us, and preset {preset.name!r} "
                f"takes {preset.solver_us:g} us"
            )
    return found
