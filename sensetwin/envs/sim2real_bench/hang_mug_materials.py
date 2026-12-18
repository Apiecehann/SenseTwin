"""Map the hanging task's product materials to Newton collider settings."""

from sensetwin.content.contact_materials import (
    GLAZED_CERAMIC,
    WALNUT,
    ContactMaterial,
)


ROLLING_MM = (0, 0.025, 0.05, 0.1)


def _settings(material: ContactMaterial, rolling_mm: float | None) -> dict:
    length = material.rolling_m if rolling_mm is None else rolling_mm * 0.001
    # MJWarp clamps zero friction to 10 µm. Disable moments at baseline.
    return {
        "condim": 6 if length else 3,
        "mu": material.sliding,
        "mu_torsional": material.torsion_m,
        "mu_rolling": length,
    }


def hang_mug_materials(rolling_mm: float | None = None) -> dict:
    """Override both lengths together for controlled resistance sweeps."""
    if rolling_mm not in (None, *ROLLING_MM):
        raise ValueError("Expected 0, 0.025, 0.05 or 0.1 mm")

    return {
        "*/CeramicMug/*": _settings(GLAZED_CERAMIC, rolling_mm),
        "*/MugRack/*": _settings(WALNUT, rolling_mm),
    }
