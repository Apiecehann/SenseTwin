"""Per-contact Coulomb-cone diagnostics for measured preloads."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ContactFrictionDiagnostic:
    """One oriented contact's tangential demand and friction allowance."""

    port_a: str
    port_b: str
    position_m: tuple[float, float, float]
    normal_force_n: float
    tangent_force_n: tuple[float, float, float]
    mu: float
    friction_limit_n: float
    sliding: bool

    @property
    def margin_n(self) -> float:
        """Positive reserve before this contact reaches its Coulomb limit."""
        return self.friction_limit_n-math.sqrt(sum(
            value*value for value in self.tangent_force_n))


def checked_friction(value: float) -> float:
    """Validate a finite non-negative friction coefficient."""
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("Contact friction must be finite and non-negative")
    return float(value)


def friction_diagnostic(port_a, port_b, position, force, normal,
                        normal_force, mu) -> ContactFrictionDiagnostic:
    """Build one diagnostic from an already oriented measured wrench."""
    tangent = tuple(value-normal_force*direction
                    for value, direction in zip(force, normal))
    limit = mu*normal_force
    sliding = math.sqrt(sum(value*value for value in tangent)) > limit
    return ContactFrictionDiagnostic(
        port_a, port_b, tuple(position), normal_force, tangent, mu,
        limit, sliding,
    )
