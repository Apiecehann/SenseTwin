"""Per-pair statistical friction energy accounting independent of impacts."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

Z0 = 412.0
ETA = 9.88e-5
REFERENCE_PRESSURE = math.sqrt(ETA * Z0 / (4.0 * math.pi))
SURFACE_PRESSURE = REFERENCE_PRESSURE
SURFACE_ETA = 4.0 * math.pi * SURFACE_PRESSURE ** 2 / Z0


@dataclass
class PairEnergy:
    """Bounded scalar ledger; no sample or travel history is retained."""
    source_id: str
    segment_id: str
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
        return ETA * self.allowance_j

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

    def audit(self):
        texture = min(self.texture_j, self.texture_allowance_j)
        unradiated = max(0.0, self.allowance_j - texture)
        return {
            "source_id": self.source_id, "segment_id": self.segment_id,
            "W_captured": self.captured_j,
            "W_allowance": self.allowance_j,
            "eta": ETA, "A_pair": self.acoustic_allowance_j,
            "A_tex": self.texture_allowance_j, "A_mod": 0.0,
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

    def entry(self, pair, source_id, segment_id):
        key = tuple(pair)
        if key not in self.pairs:
            self.pairs[key] = PairEnergy(source_id, segment_id)
        return self.pairs[key]

    def audit(self):
        rows = tuple(item.audit() for item in self.pairs.values())
        return {"pair_energy": rows, "impact_allowance_shared": False,
                "modal_allowance_shared": False}
