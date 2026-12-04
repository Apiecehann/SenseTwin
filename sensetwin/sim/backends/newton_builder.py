"""Access the Newton builder during IsaacLab v3 model callbacks."""

from __future__ import annotations

from typing import Any


def current_builder() -> Any:
    """Return the active builder instead of the removed ``NewtonManager._builder``."""
    from isaaclab.sim import SimulationContext
    from isaaclab_newton.physics.newton_manager_cfg import (
        NewtonBackendCfg,
        NewtonBuilderCfg,
    )

    sim = SimulationContext.instance()
    if sim is None:
        raise RuntimeError("Newton builder access requires an active simulation")
    backend_cfg = NewtonBackendCfg(
        physics_cfg=sim.cfg.physics,
        device=sim.device,
    )
    return sim.get_or_create_backend(
        NewtonBuilderCfg(physics_cfg=backend_cfg.physics_cfg)
    )
