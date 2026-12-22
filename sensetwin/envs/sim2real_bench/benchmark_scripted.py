"""Shared scripted control and episode outcome for Bench runs."""

from typing import Any

from . import strict_audio
from .benchmark_scoring import prepare
from .collector_entities import is_divergence
from .episode_appearance import prepare_episode_views


def prepare_script(env, headless):
    ctx = env.context(0)
    ctx.scripted = True
    if not headless:
        prepare_episode_views(env, ctx.ep_spec)
    return ctx


def controller_step(controller: Any, ctx: Any) -> bool:
    prepare(ctx)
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


def start_collection_audio(env, ctx, task, dataset):
    if not getattr(task, "drive_only", False):
        env.enable_contact_audio()
    strict_audio.start(env, ctx, task, dataset=dataset)
