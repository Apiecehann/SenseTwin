"""Admit a single fixed bilateral drive before freezing or publishing it."""

from ..physics.friction_work import validate_segment
from .modal_energy import (
    ModalEnergyError, energy_contribution_totals, modal_energy_totals,
)
from .modal_energy_objects import prepare_energy_sources


def prepare_point_energy(renderer, obs, prepared):
    _require_isolated(renderer, obs, prepared)
    item, = prepared
    validate_segment(obs.contact_points, item.source, obs.n_samples)
    prepared, energy = prepare_energy_sources(
        renderer, prepared, obs.n_samples)
    energy.update(energy_contribution_totals(
        "friction", modal_energy_totals(energy)))
    energy.update(energy_contribution_totals("impact", {}))
    return prepared, (), energy


def _require_isolated(renderer, obs, prepared):
    if obs.events or len(prepared) != 1:
        raise ModalEnergyError("expected one active friction event")
    if getattr(renderer, "modal_state", None):
        raise ModalEnergyError("point audit requires rest initial state")
    _require_candidate(prepared[0])


def _require_candidate(item):
    if not item.prescribed:
        raise ModalEnergyError("expected prescribed traction")
    if not item.banks or item.scale != 1.0:
        raise ModalEnergyError("expected unmodified friction banks")
