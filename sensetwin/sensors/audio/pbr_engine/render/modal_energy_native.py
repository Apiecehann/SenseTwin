"""Native scalar summary binding and object-owned modal audit values."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rigid.pulse import _native_quad

_ENERGY_EPS = np.finfo(np.float64).eps
_SUMMARY_SIZE = 10


class ModalEnergyError(ValueError):
    """A modal group's energy ledger is unavailable or inconsistent."""


@dataclass(frozen=True)
class ModalEnergyAudit:
    """Final scalars and worst-case values from one local modal audit."""

    vibration: float = 0.0
    input_work: float = 0.0
    radiated: float = 0.0
    loss: float = 0.0
    max_residual: float = 0.0
    max_vibration: float = 0.0
    max_work: float = 0.0
    max_radiated: float = 0.0
    max_loss: float = 0.0
    max_work_ratio: float = 1.0
    samples: int = 0

    def __add__(self, other: "ModalEnergyAudit") -> "ModalEnergyAudit":
        _finite(self)
        _finite(other)
        return ModalEnergyAudit(
            self.vibration + other.vibration,
            self.input_work + other.input_work,
            self.radiated + other.radiated,
            self.loss + other.loss,
            max(self.max_residual, other.max_residual),
            max(self.max_vibration, other.max_vibration),
            max(self.max_work, other.max_work),
            max(self.max_radiated, other.max_radiated),
            max(self.max_loss, other.max_loss),
            max(self.max_work_ratio, other.max_work_ratio),
            self.samples + other.samples,
        )

    def scaled(self, scale: float) -> "ModalEnergyAudit":
        if not np.isfinite(scale):
            raise ModalEnergyError("Energy scale must be finite")
        factor = scale * scale
        ratio = self.max_work_ratio * factor if factor else 0.0
        result = ModalEnergyAudit(
            self.vibration * factor, self.input_work * factor,
            self.radiated * factor, self.loss * factor,
            self.max_residual * factor, self.max_vibration * factor,
            self.max_work * factor, self.max_radiated * factor,
            self.max_loss * factor, ratio, self.samples,
        )
        _finite(result)
        return result

    def metadata(self) -> dict:
        return {
            "vibration_energy_j": float(self.vibration),
            "input_work_j": float(self.input_work),
            "radiated_energy_j": float(self.radiated),
            "nonradiative_loss_j": float(self.loss),
            "max_balance_residual_j": float(self.max_residual),
            "max_work_ratio": float(self.max_work_ratio),
            "audited_samples": int(self.samples),
        }


def empty_audit() -> ModalEnergyAudit:
    return ModalEnergyAudit()


def _summary_audit(values: np.ndarray, samples: int) -> ModalEnergyAudit:
    if values.shape != (_SUMMARY_SIZE,) or not np.all(np.isfinite(values)):
        raise ModalEnergyError("Modal energy summary must be finite")
    energies = values[[0, 2, 3]]
    scale = float(np.max(np.abs(energies), initial=0.0))
    tolerance = 64.0 * _ENERGY_EPS * scale
    if np.any(energies < -tolerance):
        raise ModalEnergyError("Modal energy summary has negative energy")
    return ModalEnergyAudit(*map(float, values), samples=samples)


def _resistance(bank) -> np.ndarray:
    resistance = getattr(bank, "radiation_resistance", None)
    expected = (len(bank.frequency_hz),)
    if resistance is None or np.shape(resistance) != expected:
        raise ModalEnergyError("Radiation resistance must match modal count")
    if not np.all(np.isfinite(resistance)):
        raise ModalEnergyError("Radiation resistance must be finite")
    return np.ascontiguousarray(resistance, dtype=np.float64)


def _checked_quad(bank) -> np.ndarray:
    quad = _native_quad(bank)
    if quad.shape != (len(bank.frequency_hz),):
        raise ModalEnergyError("Radiation quadrature must match modal count")
    if not np.all(np.isfinite(quad)):
        raise ModalEnergyError("Radiation quadrature must be finite")
    return quad


def _finite(audit: ModalEnergyAudit) -> None:
    values = (
        audit.vibration, audit.input_work, audit.radiated, audit.loss,
        audit.max_residual, audit.max_vibration, audit.max_work,
        audit.max_radiated, audit.max_loss, audit.max_work_ratio,
    )
    if not np.all(np.isfinite(values)):
        raise ModalEnergyError("Energy audit values must be finite")


def _require_balanced(audit: ModalEnergyAudit) -> None:
    scale = max(audit.max_vibration, audit.max_work, audit.max_radiated,
                audit.max_loss)
    tolerance = 64.0 * _ENERGY_EPS * max(audit.samples, 1) * scale
    if audit.max_residual > tolerance:
        raise ModalEnergyError(
            "Modal energy balance residual exceeds tolerance")
