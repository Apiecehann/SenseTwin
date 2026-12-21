"""Source-domain statistical friction energy and listener diagnostics."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from ..core.constants import AIR_IMPEDANCE


def texture_pressure_per_sqrt_w(plan):
    """Texture branch of the compiled slide-plan pressure calibration."""
    share = (1.0 - plan.click_share) * (1.0 - plan.structural_share)
    return plan.pressure_per_sqrt_w * math.sqrt(max(0.0, share))


def texture_efficiency(plan):
    """Full-field acoustic watts per captured friction watt."""
    pressure = texture_pressure_per_sqrt_w(plan)
    return 4.0 * math.pi * pressure ** 2 / AIR_IMPEDANCE


def acoustic_input(texture, power, calibration, sample_rate):
    """Modeled outgoing wave energy per sample on the one-metre sphere."""
    velocity = texture * (calibration / AIR_IMPEDANCE) * np.sqrt(power)
    return (4 * math.pi * AIR_IMPEDANCE / sample_rate) * velocity ** 2


@dataclass
class TextureEnergy:
    """Independent input and emission integrals for one realization."""

    input_j: float = 0.
    radiated_j: float = 0.
    expected_j: float = 0.
    mismatch_samples: int = 0

    def measure(self, incident, pressure, power, sample_rate):
        """Retain conversion errors separately from work admission."""
        from .modal_energy import check_generated_work

        values = np.asarray(pressure, dtype=float)
        scale = 4 * math.pi / (AIR_IMPEDANCE * sample_rate)
        emitted = values * values * scale
        check_generated_work(emitted, power, sample_rate,
                             "Texture radiation exceeds captured work")
        tolerance = 64 * np.finfo(float).eps * np.maximum(incident, emitted)
        matches = np.abs(incident - emitted) <= tolerance
        self.mismatch_samples += int(np.count_nonzero(
            ~(matches & np.isfinite(incident))))
        self.input_j += float(np.sum(incident))
        self.radiated_j += float(np.sum(emitted))

    def add(self, fragment):
        self.input_j += fragment.input_j
        self.radiated_j += fragment.radiated_j
        self.expected_j += fragment.expected_j
        self.mismatch_samples += fragment.mismatch_samples

    def audit(self):
        return {
            "acoustic_input_j": self.input_j,
            "acoustic_mismatch_samples": self.mismatch_samples,
            "expected_radiation_j": self.expected_j,
        }


def radiated_pcm_energy(values, sample_rate):
    """Listener diagnostic averaged across channels, integrated over time."""
    samples = np.asarray(values, dtype=np.float64)
    channels = samples.shape[1] if samples.ndim == 2 else 1
    scale = 4.0 * math.pi / (AIR_IMPEDANCE * sample_rate * channels)
    return scale * float(np.sum(samples ** 2))


class ListenerEnergyDiagnostic:
    """Count interference only where the same contact arrivals overlap."""

    def __init__(self):
        self.total_j = 0.
        self.tail = None

    def add(self, values, sample_rate, start=None, keep_from=None):
        energy = radiated_pcm_energy(values, sample_rate)
        cross = 0.
        if start is not None:
            cross = self._overlap(values, sample_rate, start, keep_from)
        self.total_j += energy + cross
        return {"self_j": energy, "cross_j": cross, "total_j": self.total_j}

    def _overlap(self, values, sample_rate, start, keep_from):
        mixed = values.copy()
        cross = 0.
        if self.tail is not None:
            previous, prior = self.tail
            prior = prior[max(0, start - previous):]
            count = min(len(prior), len(values))
            mixed[:count] += prior[:count]
            cross = _cross_energy(prior[:count], values[:count], sample_rate)
            mixed = np.concatenate((mixed, prior[count:]))
        self.tail = _remaining(mixed, start, keep_from)
        return cross


def _cross_energy(prior, current, sample_rate):
    scale = 8. * math.pi / (AIR_IMPEDANCE * sample_rate * current.shape[1])
    return scale * float(np.sum(prior * current))


def _remaining(mixed, start, keep_from):
    tail = mixed[keep_from - start:]
    active = np.flatnonzero(np.any(tail, axis=1))
    if len(active):
        return keep_from, tail[:active[-1] + 1].copy()
    return None


@dataclass
class PairEnergy:
    """Scalar ledger per source/segment/canonical-pair/contact identity."""
    source_id: str
    segment_id: str
    member_a: str
    member_b: str
    port_a: str
    port_b: str
    eta: float
    pressure_per_sqrt_w: float
    contact_mu: float | None
    reference_load_n: float
    structural_share: float
    click_share: float
    normal_pressure_per_sqrt_w: float
    texture: TextureEnergy = field(default_factory=TextureEnergy)
    captured_j: float = 0.0
    allowance_j: float = 0.0
    zero_power_forced_samples: int = 0
    active_windows: int = 0
    active_runs: int = 0
    covered_stop: int | None = None
    previous_active: bool = False
    previous_stop: int | None = None
    listener_diagnostic: dict = field(default_factory=dict)

    def owns(self, start, stop):
        """Check absolute sample ownership before adding a new interval."""
        if self.covered_stop is None:
            return True
        if stop <= self.covered_stop:
            return False
        _require_no_overlap(start, self.covered_stop)
        return True

    def add(self, captured, texture, forced_zero, allowance,
            active=False, starts_run=False, listener=None):
        self.captured_j += captured
        self.texture.add(texture)
        self.allowance_j += allowance
        self.zero_power_forced_samples += int(forced_zero)
        self.active_windows += int(active)
        self.active_runs += int(starts_run)
        if listener is not None:
            self.add_arrivals(listener)

    def add_arrivals(self, listener):
        _add_listener_diagnostic(self, listener)

    def audit(self):
        return {
            "source_id": self.source_id, "segment_id": self.segment_id,
            "member_a": self.member_a, "member_b": self.member_b,
            "port_a": self.port_a, "port_b": self.port_b,
            "W_captured": self.captured_j,
            "W_allowance": self.allowance_j,
            "eta": self.eta, **self.texture.audit(),
            "pressure_per_sqrt_w": self.pressure_per_sqrt_w,
            "contact_mu": self.contact_mu,
            "reference_load_n": self.reference_load_n,
            "structural_share": self.structural_share,
            "click_share": self.click_share,
            "normal_pressure_per_sqrt_w": self.normal_pressure_per_sqrt_w,
            "pressure_provenance": "CompiledSlidePlan.texture_branch",
            "R_tex": self.texture.radiated_j, "I_mod": 0.0, "R_mod": 0.0,
            "L_mod": 0.0, "V_mod": 0.0,
            "statistical_loss_j": None, "energy_balance_residual_j": None,
            "zero_power_forced_samples": self.zero_power_forced_samples,
            "active_windows": self.active_windows,
            "active_runs": self.active_runs,
            "listener_diagnostic": dict(self.listener_diagnostic),
        }


def _add_listener_diagnostic(entry, measured):
    for name, value in measured.items():
        key = "listener_" + name
        if name == "total_j":
            entry.listener_diagnostic[key] = value
            continue
        entry.listener_diagnostic[key] = (
            entry.listener_diagnostic.get(key, 0.0) + value)


def _require_no_overlap(start, covered_stop):
    if start < covered_stop:
        raise ValueError("Friction intervals overlap funded ownership")


@dataclass
class FrictionEnergyLedger:
    """One bounded scalar entry per stable physical contact lifecycle."""
    pairs: dict = field(default_factory=dict)
    _listeners: dict = field(default_factory=dict)
    _overlapping: set = field(default_factory=set)

    def entry(self, pair, source_id, segment_id, plan, ports=("", "")):
        key = (source_id, segment_id, pair[0], pair[1], ports[0], ports[1])
        if key not in self.pairs:
            self.pairs[key] = PairEnergy(
                source_id, segment_id, pair[0], pair[1], ports[0], ports[1],
                texture_efficiency(plan), texture_pressure_per_sqrt_w(plan),
                plan.mu, plan.reference_load_n, plan.structural_share,
                plan.click_share, plan.normal_pressure_per_sqrt_w)
        else:
            self._update_plan(self.pairs[key], plan)
        return self.pairs[key]

    def _update_plan(self, entry, plan):
        entry.eta = texture_efficiency(plan)
        entry.pressure_per_sqrt_w = texture_pressure_per_sqrt_w(plan)
        entry.contact_mu = plan.mu
        entry.reference_load_n = plan.reference_load_n
        entry.structural_share = plan.structural_share
        entry.click_share = plan.click_share
        entry.normal_pressure_per_sqrt_w = plan.normal_pressure_per_sqrt_w

    def update_plan(self, entry, plan):
        self._update_plan(entry, plan)

    def listener_energy(self, key, values, sample_rate, start, keep_from):
        if key not in self._listeners:
            self._listeners[key] = ListenerEnergyDiagnostic()
        meter = self._listeners[key]
        result = meter.add(values, sample_rate, start, keep_from)
        if meter.tail is not None:
            self._overlapping.add(meter)
        return result

    def end_window(self):
        for diagnostic in self._overlapping:
            diagnostic.tail = None
        self._overlapping.clear()

    def audit(self):
        rows = tuple(item.audit() for item in self.pairs.values())
        return {"pair_energy": rows, "impact_allowance_shared": False,
                "statistical": _statistical_totals(rows),
                "modal_allowance_shared": False}


def _statistical_totals(rows):
    return {
        "statistical_captured_j": math.fsum(r["W_captured"] for r in rows),
        "statistical_expected_j": math.fsum(
            r["expected_radiation_j"] for r in rows),
        "statistical_acoustic_input_j": math.fsum(
            r["acoustic_input_j"] for r in rows),
        "statistical_acoustic_mismatch_samples": sum(
            r["acoustic_mismatch_samples"] for r in rows),
        "statistical_radiated_j": math.fsum(r["R_tex"] for r in rows),
    }


def describe_statistics(result):
    """Keep pressure-only estimates outside the mechanical loss balance."""
    if result["statistical_captured_j"] > 0:
        result.update(energy_balance_scope="modal",
                      statistical_loss_j=None,
                      statistical_balance_residual_j=None)
    return result
