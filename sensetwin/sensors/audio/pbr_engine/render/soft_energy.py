"""Optional source-domain audit for isolated soft realizations."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..core.constants import SR
from ..material.si.catalog import resolve_si_material
from ..physics.modal.plate import plate_work_fraction
from .listener import active_listener
from .pressure_budget import (
    FULL_FIELD_CREDIT_SCALE, _power_samples, pressure_samples,
)
from .soft import SoftMixin
from .soft_modal import BankDrives, capture_impacts


@dataclass(frozen=True)
class SourceBudget:
    """A necessary passivity bound for one empirical supply."""

    available_j: float
    compact_radiation_j: float
    modal_work_j: float
    max_excess_j: float
    first_excess_sample: int | None
    empirical_storage_j: None = None
    empirical_loss_j: None = None
    balance_residual_j: None = None


@dataclass(frozen=True)
class SoftRealization:
    reference_pa: np.ndarray
    sources: dict[str, SourceBudget]
    banks: dict
    allocations: dict[str, SourceBudget]

    def check(self):
        """Reject excess on any prefix, retaining the original pressure."""
        for bank in self.banks.values():
            bank.check()
        _check_sources(self.sources)
        _check_sources(self.allocations)


def _check_sources(sources):
    for name, row in sources.items():
        at = row.first_excess_sample
        if at is not None:
            raise ValueError(f"Soft {name} exceeds work at sample {at}")


def _emitted(pressure):
    return np.square(pressure, dtype=float) / FULL_FIELD_CREDIT_SCALE


def _budget(available, compact, modal=0.):
    supply = np.cumsum(available)
    used = np.cumsum(compact + modal)
    if not np.all(np.isfinite(supply) & np.isfinite(used)):
        raise ValueError("Nonfinite soft realization")
    tolerance = 64 * np.finfo(float).eps * np.arange(1, len(used) + 1)
    excess = np.flatnonzero(used > supply * (1 + tolerance))
    first = int(excess[0]) if len(excess) else None
    return SourceBudget(
        supply[-1], np.sum(compact), np.sum(modal),
        np.max(used - supply, initial=0.), first)


def _event_sample(obs, time):
    if obs.soft_submode == "porcelain_crush" and time < 0:
        return -1
    return _timed_sample(obs, time)


def _timed_sample(obs, time):
    at = round(time * SR)
    if obs.soft_submode in {"paper_tear", "adhesive_peel"}:
        if not 0 <= time < min(obs.duration_s, obs.n_samples / SR):
            return -1
        return min(at, obs.n_samples - 1)
    return at


def _events(obs):
    result = np.zeros(obs.n_samples)
    for event in obs.events:
        at = _event_sample(obs, event.time_s)
        if 0 <= at < obs.n_samples:
            result[at] += max(0., event.energy_j)
    return result


def _sheet_material(obs):
    name = obs.primary_material
    if not name or name == "wood_medium":
        name = "paper" if obs.soft_submode == "paper_tear" else "adhesive_tape"
    return resolve_si_material(name)


def _plate_share(obs):
    if not obs.contact_kd or not obs.specimen_dims_m:
        return 1.
    return plate_work_fraction(
        _sheet_material(obs), min(obs.specimen_dims_m), obs.contact_kd)


def _power(obs):
    if obs.soft_submode in {"wood_fan_snap", "wood_cleave"}:
        return np.zeros(obs.n_samples)
    power = _power_samples(obs.power_w_48k, obs.n_samples)
    if obs.soft_submode in {"paper_tear", "adhesive_peel"}:
        power *= _plate_share(obs)
    return power / SR


class _Probe(SoftMixin):
    """Capture the unpropagated fields during production synthesis."""

    def __init__(self, renderer, count):
        self.renderer = renderer
        self.direct = defaultdict(lambda: np.zeros(count))
        self.bed = np.zeros(count)
        self.board = None
        self.fixture = None
        self.share = 0.
        self.banks = {}
        self.sources = {}
        self.allocations = {}
        self.fixture_credit = np.zeros(count)
        self.fragment_work = np.zeros(count)

    def _fixture_bank(self, obs, wall):
        bank = self.renderer._fixture_bank(obs, wall)
        self.fixture = BankDrives(bank)
        return bank

    def _observe_rub(self, skin, source, share, strikes, events):
        self.bed = skin
        self.share = share
        self.fixture.rubbing = source
        gains = self.fixture._rubbing_gain()
        self.fixture.strikes.append((0, strikes, gains))
        for event in events:
            self._allocation(self.fixture, event, len(source))

    def _observe_direct(self, key, source):
        self.direct[key] += source

    def _bed_pressure(self, obs, moving):
        self.bed = super()._bed_pressure(obs, moving)
        return self.bed

    def _release(self, obs, moving, wall):
        pressure = super()._release(obs, moving, wall)
        if obs.soft_submode in {"slice_board_sweep", "crisp_fruit_slice"}:
            self.board = pressure
        return pressure

    def _render_modal_impacts(self, bank, events, n, mass, moving, wall,
                              *, include_direct=True):
        pressure = self.renderer._render_modal_impacts(
            bank, events, n, mass, moving, wall, include_direct=include_direct)
        drives = self.fixture
        if bank is not self.fixture.bank:
            drives = BankDrives(bank)
        capture_impacts(
            drives, self.direct, events, n, mass, moving, wall, include_direct)
        if not include_direct:
            self._allocation(drives, events[0], n)
        return pressure

    def _allocation(self, drives, event, n):
        at = round(event.time_s * SR)
        credit = np.zeros(n)
        if 0 <= at < n:
            credit[at] = event.energy_j
        if drives is self.fixture:
            self.fixture_credit += credit
            return
        balance, _, work = drives.integrate(n)
        name = f"fragment_{len(self.banks)}"
        self.banks[name] = balance
        self.allocations[name] = _budget(credit, 0., work)
        self.fragment_work += work

    def _fixture_sources(self, obs, power, events):
        balance, rubbing, impact = self.fixture.integrate(obs.n_samples)
        self.banks["fixture"] = balance
        self.sources["surface"] = _budget(
            power * (1 - self.share), _emitted(self.bed))
        if self.share:
            self.sources["rubbing"] = _budget(power * self.share, 0., rubbing)
        if self.allocations:
            self.allocations["fixture"] = _budget(
                self.fixture_credit, 0., impact)
        direct = sum(map(_emitted, self.direct.values()))
        self.sources["impact"] = _budget(
            events, direct, impact + self.fragment_work)

    def _compact_sources(self, obs, pressure, power, events):
        if self.board is not None:
            scrape = _power_samples(obs.aux_power_w_48k, obs.n_samples)
            self.sources["board"] = _budget(
                events + scrape / SR, _emitted(self.board))
            self.sources["surface"] = _budget(power, _emitted(self.bed))
            return
        if obs.soft_submode != "open_cell_foam":
            power = power + events
        self.sources["surface"] = _budget(power, _emitted(pressure))

    def run(self, obs):
        pressure, _ = self._deformation_sources(obs)
        power, events = _power(obs), _events(obs)
        if self.fixture is None:
            self._compact_sources(obs, pressure, power, events)
        else:
            self._fixture_sources(obs, power, events)
        return SoftRealization(
            pressure_samples(pressure), self.sources, self.banks,
            self.allocations)


def audit_soft(renderer, obs):
    """Replay one resolved soft observation in isolation, from rest."""
    soft = obs.mechanism_kind == "soft_deform_fracture"
    if not soft or obs.verified_non_contact:
        raise ValueError("Expected an active soft observation")
    if obs.n_samples < 1:
        raise ValueError("Empty soft observation")
    token = active_listener.set(None)
    try:
        return _Probe(renderer, obs.n_samples).run(obs)
    finally:
        active_listener.reset(token)
