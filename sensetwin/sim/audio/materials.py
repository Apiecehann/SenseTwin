"""Shared acoustic material profiles and online frequency coordinates."""
from __future__ import annotations

import math

import numpy as np

__all__ = ["MATERIAL_PROFILES", "material_spectrum", "mel_center_freqs"]

# Material acoustic modal signatures: (fundamental_hz_list, decay, brightness).
MATERIAL_PROFILES: dict[str, tuple[tuple[float, ...], float, float]] = {
    "ceramic_2": ((1450.0, 2980.0, 5200.0, 7800.0), 14.0, 1.0),
    "glass_2": ((1820.0, 3650.0, 6100.0, 9200.0), 10.0, 1.15),
    "metal_2": ((920.0, 2150.0, 4420.0, 7100.0), 8.5, 1.10),
    "metal_steel_2": ((980.0, 2340.0, 4680.0, 7600.0), 8.0, 1.15),
    "wood_2": ((420.0, 890.0, 1680.0, 3100.0), 22.0, 0.72),
    "plastic_hard_2": ((640.0, 1420.0, 2850.0, 4900.0), 26.0, 0.85),
    "rubber_2": ((180.0, 390.0, 760.0, 1350.0), 35.0, 0.45),
    "cardboard_2": ((260.0, 580.0, 1220.0, 2400.0), 30.0, 0.55),
}


def material_spectrum(
    freqs: np.ndarray, material: str
) -> tuple[np.ndarray, float]:
    """Return the unchanged material spectrum and modal decay."""
    modes, decay, bright = MATERIAL_PROFILES.get(
        str(material), MATERIAL_PROFILES["plastic_hard_2"]
    )
    spec = np.full_like(freqs, 0.04, dtype=np.float32)
    for k, f0 in enumerate(modes):
        bw = max(90.0, f0 * 0.18)
        amp = (1.0 / (1.0 + 0.35 * k)) * bright
        spec += amp * np.exp(-0.5 * ((freqs - f0) / bw) ** 2)
    spec /= max(float(spec.max()), 1e-6)
    return spec, float(decay)


def mel_center_freqs(
    n_mels: int, fmin: float = 60.0, fmax: float = 16000.0
) -> np.ndarray:
    """Return the unchanged online Log-Mel centre frequencies."""
    m_min = 2595.0 * math.log10(1.0 + fmin / 700.0)
    m_max = 2595.0 * math.log10(1.0 + fmax / 700.0)
    mels = np.linspace(m_min, m_max, int(n_mels), dtype=np.float32)
    return (700.0 * (10.0 ** (mels / 2595.0) - 1.0)).astype(np.float32)
