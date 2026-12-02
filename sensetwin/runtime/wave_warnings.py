"""Pre-build warnings for controller and horizon compatibility."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sensetwin.envs.controllers import (
    build_controller,
    resets_per_environment,
)
from sensetwin.runtime.plan import Wave


def controller_budget(controller_name: str) -> int | None:
    """Returns a scripted controller's declared step budget."""
    if controller_name != "scripted":
        return None
    from sensetwin.envs.controllers.scripted import (
        PickPlaceScriptedController,
    )

    return int(PickPlaceScriptedController().total_steps)


def horizon_warnings(
    cfg: Any,
    wave: Wave,
    names: Sequence[str],
) -> tuple[str, ...]:
    """Returns slots whose controller exceeds the episode horizon."""
    dt = float(cfg.sim.dt) * int(cfg.decimation)
    horizon = int(round(float(cfg.episode_length_s) / dt)) if dt > 0 else 0
    return tuple(_horizon_warnings(cfg, wave, names, horizon))


def _horizon_warnings(
    cfg: Any,
    wave: Wave,
    names: Sequence[str],
    horizon: int,
) -> list[str]:
    lines: list[str] = []
    for name, slot in zip(names, wave.slots, strict=True):
        warning = _horizon_warning(cfg, name, slot, horizon)
        if warning is not None:
            lines.append(warning)
    return lines


def _horizon_warning(
    cfg: Any,
    name: str,
    slot: Any,
    horizon: int,
) -> str | None:
    budget = controller_budget(slot.controller)
    if budget is None or horizon >= budget:
        return None
    return (
        f"slot {name!r}: controller {slot.controller!r} "
        f"declares {budget} control steps and the horizon is "
        f"{horizon} ({float(cfg.episode_length_s):g} s); an "
        f"episode that ends there reports a failure the "
        f"controller never had the time to avoid"
    )


def reuse_warnings(
    cfg: Any,
    wave: Wave,
    names: Sequence[str],
) -> tuple[str, ...]:
    """Returns slots that would reuse a non-resettable controller."""
    del cfg
    lines: list[str] = []
    for name, slot in zip(names, wave.slots, strict=True):
        warning = _reuse_warning(name, slot)
        if warning is not None:
            lines.append(warning)
    return tuple(lines)


def _reuse_warning(name: str, slot: Any) -> str | None:
    if slot.episodes <= slot.num_envs:
        return None
    controller = build_controller(slot.controller)
    if resets_per_environment(controller):
        return None
    return (
        f"slot {name!r}: controller {slot.controller!r} is one "
        f"schedule shared by every environment and cannot be "
        f"reset per environment, but the slot asks for "
        f"{slot.episodes} episodes in {slot.num_envs}; every "
        f"episode after the first per environment would replay "
        f"its last phase - give it one episode per environment, "
        f"or a controller that declares resets_per_environment"
    )
