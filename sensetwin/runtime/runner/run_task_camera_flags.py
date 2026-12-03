"""Apply camera lens and observation flags before a run builds its scene."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from sensetwin.config.settings import ConfigFileError
from sensetwin.sensors.vision.camera import camera_mounts
from sensetwin.sensors.vision.rays import limitation
from sensetwin.sensors.views import ViewsConfigFile, read_views_config




def parse_camera_flag(values: list[str] | None, name: str) -> tuple[str | None, dict[str, str]]:
    """Splits a repeated ``[VIEW=]VALUE`` camera flag into the run-wide value and the per-view ones.

    One scope written into one value is one rule: ``--camera-projection fisheye_equidistant`` is every declared view and
    ``--camera-projection wrist=fisheye_equidistant`` is that view alone. A value never contains an ``=`` (no projection
    mode and no angle does), so a value that names a view is read as one and there is nothing to disambiguate.

    Args:
        values: What the flag was given, or ``None`` when it was not used.
        name: The flag's own name, for the refusals.

    Returns:
        ``(every_view, per_view)``: the value stated for every view or ``None``, and view name to its own value.

    Raises:
        ValueError: If a use is empty, names no view, or names one view's lens twice.
    """
    everything: str | None = None
    per_view: dict[str, str] = {}
    for entry in values or ():
        view, separator, value = str(entry).strip().partition("=")
        if not separator:
            if not view:
                raise ValueError(f"{name} was given an empty value")
            everything = view
            continue
        view, value = view.strip(), value.strip()
        if not view or not value:
            raise ValueError(f"{name} {entry!r} is not '[VIEW=]VALUE': it names a view and a value, or just a value")
        if view in per_view:
            raise ValueError(f"{name} states {view}'s value twice ({per_view[view]!r} and {value!r}); one view has one")
        per_view[view] = value
    return everything, per_view


def parse_angle(text: str, name: str) -> float:
    """Returns a camera field of view parsed from a command-line value.

    Args:
        text: The flag's value.
        name: What to call it in the refusal.

    Returns:
        The angle [deg].

    Raises:
        ValueError: If the value is not a number.
    """
    try:
        return float(text)
    except ValueError:
        raise ValueError(
            f"{name} takes a field of view in degrees and was given "
            f"{text!r}"
        ) from None


def apply_camera_lens_flags(
    cfg: Any, views: Sequence[str], *, projection: list[str] | None, fov: list[str] | None
) -> None:
    """Writes the camera lens flags into a task config, in place.

    Applied to the config and not to the scene, because the config is what states a lens and the scene is built from it
    afterwards — the same place every other command-line override lands. **Both scopes are stated on the entries**
    (:meth:`tasks.cfg.SensorsCfg.state_lens`): a ``VIEW=`` one on that view alone, and an unscoped one on every camera the
    run carries, which is what "this run's cameras are fisheyes" means. The block's own ``projection``/``fov_deg`` are
    what an entry that states *no* lens gets, and a camera entry states its whole mount — so a flag that wrote the block
    would leave every shipped camera drawing the lens its sheet states, which is the opposite of what "instead of the one
    its entry states" means (`docs/02-tasks` §13). Stating it per entry also keeps each camera's own angle: a projection
    on its own re-draws that camera through the new map at the field of view it had.

    Args:
        cfg: The task config, already built and not yet used to build anything.
        views: The views the task declares, in panel order.
        projection: What ``--camera-projection`` was given, or ``None``.
        fov: What ``--camera-fov`` was given, or ``None``.

    Raises:
        ValueError: If a flag names a view the task does not carry, or an angle that is not a number. Both are usage
            errors: the config has already been built, so the task's own ``__post_init__`` checks have run and cannot
            see them.
    """
    projections, radial = parse_camera_flag(projection, "--camera-projection")
    angles, per_view_angles = parse_camera_flag(fov, "--camera-fov")
    named = sorted({*radial, *per_view_angles})
    unknown = [view for view in named if view not in views]
    if unknown:
        raise ValueError(
            f"the camera lens flags name {unknown}, which this task does not carry (its views are {list(views) or 'none'}"
            f"); a lens for a camera that is never built is a setting that would never land"
        )
    sensors = cfg.sensors
    whole_run = None if angles is None else parse_angle(angles, "--camera-fov")
    for view in views:
        sensors.state_lens(view, projection=projections, fov_deg=whole_run)
    for view, value in radial.items():
        sensors.state_lens(view, projection=value)
    for view, value in per_view_angles.items():
        sensors.state_lens(view, fov_deg=parse_angle(value, f"--camera-fov {view}="))

def state_observed(cfg: Any, observe: Sequence[str]) -> None:
    """Marks which cameras a run observes, in place, by re-roling their entries.

    What ``--camera-observe`` means to a task config, and the one place a command line writes a *role*: an observed camera
    is the entry whose role is :data:`~sensetwin.sensors.kinds.ROLE_OBSERVE`
    (:attr:`tasks.cfg.SensorsCfg.observe`), so the flag re-states the role of every camera entry the task carries — the
    ones it names as observed, and the rest as recorded — which is what "the observed set is exactly this list" means.
    **The rule itself is** :meth:`tasks.cfg.SensorsCfg.state_observe`, so a flag and a config file cannot come to mean two
    different things.

    Args:
        cfg: The task config, already built and not yet used to build anything. Modified in place.
        observe: The cameras to observe, in axis order [-]. Every other camera entry is stated as recorded.

    Raises:
        ValueError: If the config declares no sensor block, or a name is not one of its cameras; see
            :meth:`tasks.cfg.SensorsCfg.state_observe`.
    """
    sensors = getattr(cfg, "sensors", None)
    if sensors is None:
        raise ValueError(
            f"{type(cfg).__name__} declares no sensor block, so --camera-observe has no entry to state a role for; a "
            f"task states its sensors and this flag says which of them the MDP reads"
        )
    sensors.state_observe(observe)
