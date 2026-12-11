"""Keep unmeasured telemetry on the calibrated two-body render path.

Telemetry supplies abstract support-port pairings but no sustained-contact
measured preloads. Group compilation therefore cannot invent static loads; this
adapter always returns an explicit legacy reason so the caller continues its
existing calibrated two-body rendering.
"""
from __future__ import annotations

import numpy as np


def render_groups(renderer, state) -> str:
    """Return the explicit reason telemetry keeps its two-body plan."""
    return _legacy_reason(state) or "missing_measured_preloads"


def _legacy_reason(state) -> str | None:
    if not state.events:
        return "no_events"
    if _support_metered(state.obs):
        return "support_metered"
    return _bank_calibration(state.obs) or _plan_misalignment(state)


def _support_metered(obs) -> bool:
    """A clip that meters support states lift-off through its bank mask."""
    n = obs.n_samples
    load = np.asarray(obs.load_n_48k)
    power = np.asarray(obs.power_w_48k)
    return bool((load.shape == (n,) and np.any(load > 0.0))
                or (power.shape == (n,) and np.any(power > 0.0)))


def _bank_calibration(obs):
    """The calibrations that act on both banks at once."""
    if obs.slide_submode == "ridged_scrape":
        return "ridged_scrape"
    if obs.joint_submode == "tape_measure":
        return "tape_measure"
    return None


def _plan_misalignment(state):
    if any(event.a_on_support for event in state.events):
        return "seated_striker"
    if len(state.plan.contacts) != len(state.events):
        return "merged_events"
    return None
