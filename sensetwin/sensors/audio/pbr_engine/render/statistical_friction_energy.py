"""Per-pair statistical friction energy accounting independent of impacts."""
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
    """Radiated joules from committed PCM, averaged over microphones."""
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim == 1:
        mean_square = float(np.mean(samples ** 2))
    else:
        mean_square = float(np.mean(np.mean(samples ** 2, axis=-1)))
    scale = 4.0 * math.pi * samples.shape[0] / (
        AIR_IMPEDANCE * sample_rate)
    return max(0.0, scale * mean_square)


@dataclass
class PairEnergy:
    """Bounded scalar ledger; no sample or travel history is retained."""
    source_id: str
    segment_id: str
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
    modulation_j: float = 0.0
    modal_loss_j: float = 0.0
    modal_viscous_j: float = 0.0
    unradiated_j: float = 0.0
    zero_power_forced_samples: int = 0
    hold_samples: int = 0
    energy_scale_caps: int = 0
    active_windows: int = 0
    active_runs: int = 0

    @property
    def acoustic_allowance_j(self):
        return self.funded_j

    @property
    def texture_allowance_j(self):
        return self.acoustic_allowance_j

    def add(self, captured, texture, forced_zero, held, allowance,
            active=False, starts_run=False, capped=False):
        self.captured_j += max(0.0, captured)
        self.texture_j += max(0.0, texture)
        self.allowance_j += max(0.0, allowance)
        self.zero_power_forced_samples += int(forced_zero)
        self.hold_samples += int(held)
        self.energy_scale_caps += int(capped)
        self.active_windows += int(active)
        self.active_runs += int(starts_run)
        self.unradiated_j = max(
            0.0, self.allowance_j - self.texture_j - 0.0)

    def fund(self, allowance):
        """Reserve this chunk's plan-derived acoustic work before PCM commit."""
        self.funded_j += max(0.0, self.eta * allowance)

    def audit(self):
        texture = self.texture_j
        unradiated = max(0.0, self.allowance_j - texture)
        return {
            "source_id": self.source_id, "segment_id": self.segment_id,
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
            "R_tex": texture, "I_mod": 0.0, "R_mod": 0.0,
            "L_mod": self.modal_loss_j, "V_mod": self.modal_viscous_j,
            "W_unradiated": unradiated,
            "zero_power_forced_samples": self.zero_power_forced_samples,
            "hold_samples": self.hold_samples,
            "energy_scale_caps": self.energy_scale_caps,
            "active_windows": self.active_windows,
            "active_runs": self.active_runs,
        }


@dataclass
class FrictionEnergyLedger:
    """One scalar entry per stable pair/segment, never per audio sample."""
    pairs: dict = field(default_factory=dict)

    def entry(self, pair, source_id, segment_id, plan):
        key = tuple(pair)
        if key not in self.pairs:
            self.pairs[key] = PairEnergy(
                source_id, segment_id, texture_efficiency(plan),
                texture_pressure_per_sqrt_w(plan), plan.mu,
                plan.reference_load_n, plan.structural_share,
                plan.click_share, plan.normal_pressure_per_sqrt_w)
        else:
            self.pairs[key].eta = texture_efficiency(plan)
            self.pairs[key].pressure_per_sqrt_w = (
                texture_pressure_per_sqrt_w(plan))
            self.pairs[key].contact_mu = plan.mu
            self.pairs[key].reference_load_n = plan.reference_load_n
            self.pairs[key].structural_share = plan.structural_share
            self.pairs[key].click_share = plan.click_share
            self.pairs[key].normal_pressure_per_sqrt_w = (
                plan.normal_pressure_per_sqrt_w)
        return self.pairs[key]

    def audit(self):
        rows = tuple(item.audit() for item in self.pairs.values())
        return {"pair_energy": rows, "impact_allowance_shared": False,
                "modal_allowance_shared": False}
