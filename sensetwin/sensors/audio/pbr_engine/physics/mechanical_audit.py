"""Read-only vibration balance for fixed-parameter mechanical systems."""

from dataclasses import dataclass
from math import fsum, isfinite


@dataclass(frozen=True, slots=True)
class MechanicalAudit:
    """Port work is positive into the structure and attached air."""

    opening_j: float
    closing_j: float
    contact_j: float
    actuator_j: float
    dissipated_j: float
    radiated_j: float
    losses_valid: bool

    @property
    def _terms(self):
        return (
            self.opening_j, -self.closing_j, self.contact_j,
            self.actuator_j, -self.dissipated_j, -self.radiated_j,
        )

    @property
    def residual_j(self):
        return fsum(self._terms)

    @property
    def balanced(self):
        if not all(map(isfinite, self._terms)):
            return False
        tolerance = 1e-13 + 1e-10 * fsum(map(abs, self._terms))
        return all((
            self.losses_valid,
            min(self.dissipated_j, self.radiated_j) >= 0,
            abs(self.residual_j) <= tolerance,
        ))
