"""Per-observation source plans shared by reference and listener renders."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

_RIGID_MECHANISMS = frozenset({
    "curved_track_roll", "solid_block_slide_impact",
    "hollow_vessel_nesting", "elastic_bounce", "open_vessel_chime",
    "hollow_box_lid_tap", "solid_sphere_roll_collide",
    "heavy_disc_precession", "planar_guided_slide",
})
_GROUP_MECHANISMS = frozenset({"assembly_impact", "group_impact"})


@dataclass
class SourceRenderPlan:
    """One observation's read-only source state and private output buffers."""

    renderer: Any
    obs: Any
    prepared: Any

    def render(self) -> tuple[np.ndarray, dict]:
        """Render the reference or active listener into fresh output arrays."""
        return self.prepared.render(self.renderer, self.obs)

    def render_channels(self, contexts) -> list | None:
        """Render packed channels when the prepared mechanism supports it."""
        render = getattr(self.prepared, "render_channels", None)
        if render is None:
            return None
        return render(self.renderer, self.obs, contexts)

    def close(self) -> None:
        """Release compiled source state at the observation boundary."""
        self.prepared = None

    @property
    def object_energy(self) -> bool:
        """Whether this plan owns source energy instead of listener credit."""
        return getattr(self.prepared, "object_energy", False)

    def reference_metadata(self) -> dict:
        """Metadata for a plan that needs no budget-only reference render."""
        return dict(self.prepared.meta)


def prepare_source_plan(renderer, obs) -> SourceRenderPlan | None:
    """Prepare supported mechanisms once, or select the legacy entry point."""
    if not _eligible(renderer, obs):
        return None
    _resolve_contact(obs)
    prepared = _prepare_supported(renderer, obs)
    if prepared is None:
        return None
    return SourceRenderPlan(renderer, obs, prepared)


def _resolve_contact(obs):
    if obs.mechanism_kind not in _GROUP_MECHANISMS:
        from ..evidence.friction_validation import resolve_observation_contact
        resolve_observation_contact(obs)


def _eligible(renderer, obs) -> bool:
    if getattr(obs, "verified_non_contact", False):
        return False
    return _eligible_mechanism(renderer, obs)


def _eligible_mechanism(renderer, obs) -> bool:
    if not hasattr(obs, "mechanism_kind"):
        return False
    if getattr(obs, "friction_sources", ()):
        return True
    return _supports_rigid_bank(renderer)


def _supports_rigid_bank(renderer) -> bool:
    batch = getattr(renderer, "native_batch", None)
    return callable(getattr(batch, "run", None))


def _prepare_supported(renderer, obs):
    if _uses_friction_prepared(obs):
        from .friction_prepared import prepare_friction_source
        return prepare_friction_source(renderer, obs)
    return _prepare_non_friction(renderer, obs)


def _uses_friction_prepared(obs) -> bool:
    if getattr(obs, "friction_sources", ()):
        return True
    return _measured_event_route(obs)


def _measured_event_route(obs) -> bool:
    if not getattr(obs, "group_auto_measured", False):
        return False
    statistical = getattr(obs, "_stream_statistical_friction", False)
    if _has_sustained_group_evidence(obs) and not statistical:
        return False
    return _all_events_measured(obs)


def _all_events_measured(obs) -> bool:
    events = getattr(obs, "events", ())
    measured = tuple(getattr(event, "contact", None) is not None
                     for event in events)
    if not any(measured):
        return False
    _require_all_measured(measured)
    return True


def _has_sustained_group_evidence(obs) -> bool:
    fields = ("group_holds", "group_loads", "group_preloads",
              "group_supports", "group_support_preloads")
    return any(getattr(obs, name, ()) for name in fields)


def _require_all_measured(measured) -> None:
    if all(measured):
        return
    from .friction_source_plan import FrictionRenderError
    raise FrictionRenderError(
        "Automatic events must all carry measured contacts")


def _prepare_non_friction(renderer, obs):
    if obs.mechanism_kind in _RIGID_MECHANISMS:
        return _prepare_rigid(renderer, obs)
    if obs.mechanism_kind in _GROUP_MECHANISMS:
        from .group_prepared import prepare_group_source
        return prepare_group_source(renderer, obs)
    return None


def _prepare_rigid(renderer, obs):
    from .rigid.prepared import prepare_rigid_source

    # Guided contacts can redistribute measured power before eligibility
    # is known. Other rigid contacts retain their positive meter samples.
    if obs.mechanism_kind != "planar_guided_slide":
        power = np.asarray(obs.power_w_48k)
        if power.shape == (obs.n_samples,) and np.any(power > 0):
            return None
    return prepare_rigid_source(renderer, obs)


def readonly(*arrays: np.ndarray) -> None:
    """Protect shared source arrays without replacing their storage."""
    for array in arrays:
        if isinstance(array, np.ndarray):
            array.setflags(write=False)


def readonly_bank(bank) -> None:
    """Freeze every numeric array owned by a cached modal bank."""
    for name in ("frequency_hz", "rt60_s", "mass_kg", "radiation_gain",
                 "radiation_resistance", "per_event_pickup_gains", "loss_eta",
                 "plate_wavenumbers"):
        readonly(getattr(bank, name, None))
