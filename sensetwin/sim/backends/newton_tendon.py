"""Fixed-tendon control for SenseTwin's coupled Newton managers."""

from __future__ import annotations

from typing import Any


def create_fixed_tendon_control(manager: Any, articulation: Any) -> Any:
    """Delegate tendon control to the MJWarp adapter used by the rigid half."""
    from isaaclab_newton.physics.mjwarp_tendon_control import (
        MjWarpTendonControl,
    )

    return MjWarpTendonControl.create(articulation, manager.get_model())
