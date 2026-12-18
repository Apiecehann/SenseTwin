"""Shared scripted control and episode outcome for Bench runs."""

from typing import Any

from .collector_entities import is_divergence
from .episode_appearance import prepare_episode_views


def prepare_script(env, headless):
    ctx = env.context(0)
    ctx.scripted = True
    if not headless:
        prepare_episode_views(env, ctx.ep_spec)
    return ctx


def controller_step(controller: Any, ctx: Any) -> bool:
    try:
        controller.step(ctx)
    except (ValueError, RuntimeError) as error:
        if is_divergence(error):
            return True
        raise
    return bool(getattr(controller, "failed", False))


def set_context(ctx: Any, step: int) -> None:
    """Writes the control clock a controller reads."""
    ctx.step_idx = step
    ctx.time_s = step / 30.0
    ctx.custom_activity = 0.0
    ctx.custom_speed = 0.0


def outcome(
    task: Any,
    ctx: Any,
    diverged: bool,
    controller: Any,
) -> tuple[bool, dict[str, Any]]:
    """Returns the task's success and metrics for the finished episode."""
    if getattr(controller, "failed", False):
        return False, {
            "controller_failed": True,
            "reason": str(controller.failure),
            "step": int(ctx.step_idx),
            "phase": str(ctx.phase),
        }
    if diverged:
        return False, {
            "sim_diverged": True,
            "step": int(ctx.step_idx),
            "phase": str(ctx.phase),
        }
    return task.check_success(ctx)
