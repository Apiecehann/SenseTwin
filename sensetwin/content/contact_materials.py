"""Contact profiles in SI units for rigid product colliders."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ContactMaterial:
    sliding: float
    torsion_m: float
    rolling_m: float


# Preserve the authored slide coefficient. Both rolling lengths are
# engineering estimates. Keep spin above the 10 µm floor after rounding.
GLAZED_CERAMIC = ContactMaterial(3.0, 1.01e-5, 5e-5)
WALNUT = ContactMaterial(3.0, 1.01e-5, 5e-5)
