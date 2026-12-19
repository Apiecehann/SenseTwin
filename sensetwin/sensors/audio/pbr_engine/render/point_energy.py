"""Admit a single fixed bilateral drive before freezing or publishing it."""
import numpy as np

from ..physics.friction_work import friction_prefixes
from .modal_energy import (
    ModalEnergyError, _accumulate, _metadata, empty_audit,
    energy_contribution_totals, modal_energy_totals,
)
from .modal_energy_batch import run_audits
from .modal_energy_objects import OwnerMap, grouped_bank_drives, source_key


def prepare_point_energy(renderer, obs, prepared):
    _require_isolated(renderer, obs, prepared)
    item, = prepared
    stops, limits = friction_prefixes(
        obs.contact_points, item.source, obs.n_samples)
    limits = np.repeat(limits, np.diff(stops, prepend=0))
    stops = np.arange(1, obs.n_samples + 1)
    groups = grouped_bank_drives(prepared, OwnerMap(prepared))
    specs = [_spec(group, stops) for group in groups.values()]
    audits = run_audits(renderer, specs)
    owners, total, work = _combine(groups, audits, stops)
    _require_feasible(work, limits, stops)
    detail = {**total.metadata(), "scale": 1.0,
              "point_allowance_j": float(limits[-1]),
              "min_prefix_margin_j": float(np.min(limits - work))}
    energy = _metadata(owners, {source_key(item): detail})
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
    if not item.banks or item.scale != 1.0:
        raise ModalEnergyError("expected unmodified friction banks")


def _spec(group, stops):
    _, bank, segments = group
    if len(segments) != 1:
        raise ModalEnergyError("ambiguous point bank ownership")
    start, drive = segments[0]
    width = drive.shape[1]
    if start < 0 or start + width > stops[-1]:
        raise ModalEnergyError("uncovered point drive")
    return bank, drive, None, 0, np.clip(stops - start, 0, width)


def _combine(groups, audits, stops):
    work = np.zeros(len(stops))
    total = empty_audit()
    owners = {}
    for (owner, _), (audit, prefix) in zip(groups, audits, strict=True):
        _accumulate(owners, owner, audit)
        total += audit
        work += prefix
    return owners, total, work


def _require_feasible(work, limits, stops):
    if not np.isfinite(work).all():
        raise ModalEnergyError("non-finite joint work")
    failed = np.flatnonzero((work > limits) | (limits < 0))
    if failed.size:
        i = failed[0]
        raise ModalEnergyError(
            f"infeasible friction prefix at sample {stops[i]} "
            f"({work[i]} J requested, {limits[i]} J available)")
