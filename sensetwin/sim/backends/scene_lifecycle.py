"""Release a failed scene construction without losing its original exception (docs/02-tasks §3)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

_ENV_RESOURCES = (
    "command_manager", "reward_manager", "termination_manager", "curriculum_manager",
    "viewport_camera_controller", "action_manager", "observation_manager", "event_manager",
    "recorder_manager", "_window", "scene",
)


def _stack() -> tuple[Any, Any, Any]:
    """Resolve lifecycle APIs only when constructing a scene, not when importing this helper."""
    from isaaclab.physics import PhysicsManager
    from isaaclab.sim import SimulationContext
    from isaaclab.sim.utils import stage

    return SimulationContext, PhysicsManager, stage


@contextmanager
def scene_construction(env: Any) -> Iterator[None]:
    """Own a new simulation until construction succeeds, including callbacks registered before it exists.

    The pinned stack deregisters callbacks through handles but the pad binder also creates a PHYSICS_READY
    registration whose handle is internal. Snapshot the manager's registry IDs to cover both registrations;
    before a simulation exists, only registrations made inside this construction are removed.

    The stack's normal close deletes managers without checking whether they were built. On an incomplete build
    release only resources which exist, then use the simulation's public cleanup API. Mark the environment closed
    so its destructor does not attempt the incomplete close again.
    """
    env._is_closed = True
    context, physics, stage = _stack()
    if context.instance() is not None or getattr(physics, "_sim", None) is not None:
        raise RuntimeError("One live simulation is allowed per process; close the existing environment first.")
    callbacks_before = set(physics._callbacks)
    stage_before = stage.get_current_stage()
    try:
        yield
    except BaseException as error:
        env._is_closed = True
        cleanup_errors: list[Exception] = []
        for name in _ENV_RESOURCES:
            env.__dict__.pop(name, None)
        try:
            if context.instance() is not None:
                context.clear_instance()
            else:
                # SimulationContext publishes its singleton only after initialization succeeds.
                # Its physics manager may already refer to that partially initialized context.
                partial_sim = getattr(physics, "_sim", None)
                if partial_sim is not None:
                    partial_sim.physics_manager.close()
        except Exception as cleanup_error:
            cleanup_errors.append(cleanup_error)
        # A constructor can fail before publishing a context but after opening its stage.
        try:
            current_stage = stage.get_current_stage()
            if current_stage is not None and current_stage is not stage_before:
                stage.close_stage()
        except Exception as cleanup_error:
            cleanup_errors.append(cleanup_error)
        for callback_id in set(physics._callbacks) - callbacks_before:
            try:
                physics.deregister_callback(callback_id)
            except Exception as cleanup_error:
                cleanup_errors.append(cleanup_error)
        for cleanup_error in cleanup_errors:
            error.add_note(f"Scene cleanup also failed: {type(cleanup_error).__name__}: {cleanup_error}")
        raise
