"""Observe task evidence independently of the source of actions."""

from __future__ import annotations

from typing import Any


class Tracker:
    """One observer per active episode. Only contact is opt-in."""

    contact = None

    def before(self, ctx):
        """Observe state before targets change."""

    def after(self, ctx):
        """Record evidence after force publication and scene callbacks."""

    def result(self, ctx):
        """Use the task predicate unless the observer specializes it."""
        return ctx.task.check_success(ctx)


def _make_tracker(ctx):
    from . import score_3d, score_aud, score_omni, score_tac

    task = getattr(ctx, "task", None)
    prefix = getattr(task, "task_id", "").partition("_")[0]
    families = {
        "3d": score_3d,
        "aud": score_aud,
        "omni": score_omni,
        "tac": score_tac,
    }
    if prefix in families:
        return families[prefix].make_tracker(ctx)
    return Tracker()


def prepare(ctx):
    """Scripted runners call before controller.step, advance also guards."""
    if vars(ctx).get("_observing"):
        return
    if "_tracker" not in vars(ctx):
        ctx._tracker = _make_tracker(ctx)
    ctx._tracker.before(ctx)
    ctx._observing = True


def before_control(states):
    for state in states:
        if state.active:
            _prepare_world(state.context)


def _prepare_world(ctx):
    if not vars(ctx).get("scripted"):
        ctx.step_idx = vars(ctx).get("_controls", 0)
        origin = vars(ctx).setdefault("_control_origin", ctx.time_s)
        ctx.time_s = origin + ctx.step_idx * ctx.dt
    prepare(ctx)


def after_control(states):
    for state in states:
        if getattr(state, "active", False):
            ctx = state.context
            ctx._tracker.after(ctx)
            ctx._observing = False
            ctx._controls = ctx.step_idx + 1


def score(task, ctx):
    tracker = vars(ctx).get("_tracker")
    if tracker is None:
        return task.check_success(ctx)
    return tracker.result(ctx)


def outcome(
    task: Any,
    ctx: Any,
    diverged: bool,
    controller: Any,
) -> tuple[bool, dict[str, Any]]:
    """Returns the task's success and metrics for the scripted episode."""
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
    return score(task, ctx)
