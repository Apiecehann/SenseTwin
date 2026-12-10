"""Coherent and fallback radiation projection for assembled components."""
from __future__ import annotations

import numpy as np

from ...core.constants import AIR_IMPEDANCE, PI
from .model import ComponentModel


def _fallback_amplitude(component: ComponentModel) -> np.ndarray:
    return np.sqrt(
        AIR_IMPEDANCE / (4.0 * PI)
        * np.maximum(component.radiation_resistance, 0.0)
    )


def _component_radiation(component: ComponentModel, block: np.ndarray,
                         frequencies: np.ndarray) -> np.ndarray:
    aperture = getattr(component, "aperture", None)
    if aperture is None:
        return block.T @ _fallback_amplitude(component)
    out = np.empty(len(frequencies), dtype=complex)
    for index, frequency in enumerate(frequencies):
        out[index] = np.dot(block[:, index], aperture.gain_at(float(frequency)))
    return out


def radiation_gain(components: list[ComponentModel], offsets: dict[str, int],
                   vectors: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """Coherent complex one-metre gain of every assembled mode."""
    gain = np.zeros(vectors.shape[1], dtype=complex)
    for component in components:
        start = offsets[component.element_id]
        size = component.M.shape[0]
        gain += _component_radiation(
            component, vectors[start:start + size], frequencies)
    return gain
