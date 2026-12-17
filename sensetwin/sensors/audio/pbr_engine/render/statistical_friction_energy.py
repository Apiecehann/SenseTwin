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


def radiated_pcm_energy(values, sample_rate):
    """Radiated joules from PCM, averaged over microphones."""
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim == 1:
        mean_square = float(np.mean(samples ** 2))
    else:
        mean_square = float(np.mean(np.mean(samples ** 2, axis=-1)))
    scale = 4.0 * math.pi * samples.shape[0] / (
        AIR_IMPEDANCE * sample_rate)
    return max(0.0, scale * mean_square)


class ListenerEnergyDiagnostic:
    """Bounded per-channel sums; never funds or caps source pressure."""

    def __init__(self):
        self.previous = None
        self.squares = None
        self.count = 0

    def add(self, values, sample_rate):
        samples = np.asarray(values, dtype=float)
        if samples.ndim == 1:
            samples = samples[:, None]
        squares = np.sum(samples ** 2, axis=0)
        cross = _boundary_cross(self.previous, samples)
        self.squares = squares if self.squares is None else (
            self.squares + squares + cross)
        self.previous = samples[-1:].copy()
        self.count += len(samples)
        scale = 4.0 * math.pi / (AIR_IMPEDANCE * sample_rate)
        return {"self_j": float(scale * np.sum(squares) / len(samples)),
                "cross_j": float(scale * np.sum(cross) / len(samples)),
                "total_j": float(scale * np.sum(self.squares) / self.count)}


def _boundary_cross(previous, samples):
    if previous is None or previous.shape[1] != samples.shape[1]:
        return np.zeros(samples.shape[1])
    return 2.0 * previous[0] * samples[0]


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
    funded_j: float = 0.0
    captured_j: float = 0.0
    allowance_j: float = 0.0
    texture_j: float = 0.0
    zero_power_forced_samples: int = 0
    active_windows: int = 0
    active_runs: int = 0
    covered_stop: int | None = None
    previous_active: bool = False
    previous_stop: int | None = None
    listener_diagnostic: dict = field(default_factory=dict)

    @property
    def acoustic_allowance_j(self):
        return self.funded_j

    @property
    def texture_allowance_j(self):
        return self.acoustic_allowance_j

    def claim(self, start, stop):
        """Reject overlapping ownership and ignore already funded intervals."""
        if self.covered_stop is None:
            self.covered_stop = stop
            return True
        if stop <= self.covered_stop:
            return False
        _require_no_overlap(start, self.covered_stop)
        self.covered_stop = stop
        return True

    def fund(self, allowance, eta=None):
        efficiency = self.eta if eta is None else eta
        self.funded_j += max(0.0, efficiency * allowance)

    def add(self, captured, texture, forced_zero, allowance,
            active=False, starts_run=False, listener=None):
        self.captured_j += max(0.0, captured)
        self.texture_j += max(0.0, texture)
        self.allowance_j += max(0.0, allowance)
        self.zero_power_forced_samples += int(forced_zero)
        self.active_windows += int(active)
        self.active_runs += int(starts_run)
        if listener is not None:
            _add_listener_diagnostic(self, listener)

    def audit(self):
        return {
            "source_id": self.source_id, "segment_id": self.segment_id,
            "member_a": self.member_a, "member_b": self.member_b,
            "port_a": self.port_a, "port_b": self.port_b,
            "W_captured": self.captured_j,
            "W_allowance": self.allowance_j,
            "eta": self.eta, "A_pair": self.acoustic_allowance_j,
            "A_tex": self.texture_allowance_j, "A_mod": 0.0,
            "pressure_per_sqrt_w": self.pressure_per_sqrt_w,
            "contact_mu": self.contact_mu,
            "reference_load_n": self.reference_load_n,
            "structural_share": self.structural_share,
            "click_share": self.click_share,
            "normal_pressure_per_sqrt_w": self.normal_pressure_per_sqrt_w,
            "pressure_provenance": "CompiledSlidePlan.texture_branch",
            "R_tex": self.texture_j, "I_mod": 0.0, "R_mod": 0.0,
            "L_mod": 0.0, "V_mod": 0.0,
            "W_unradiated": self.allowance_j - self.texture_j,
            "zero_power_forced_samples": self.zero_power_forced_samples,
            "active_windows": self.active_windows,
            "active_runs": self.active_runs,
            "listener_diagnostic": dict(self.listener_diagnostic),
        }


def _add_listener_diagnostic(entry, measured):
    for name, value in measured.items():
        key = "listener_" + name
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

    def listener_energy(self, key, values, sample_rate):
        if key not in self._listeners:
            self._listeners[key] = ListenerEnergyDiagnostic()
        return self._listeners[key].add(values, sample_rate)

    def audit(self):
        rows = tuple(item.audit() for item in self.pairs.values())
        return {"pair_energy": rows, "impact_allowance_shared": False,
                "modal_allowance_shared": False}
