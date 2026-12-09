"""One complex radiation gain per mode, from the face the mode carries.

Every compiled mode now names a physical surface, so its pressure is the one
retarded Rayleigh integral of that surface. There is no second gain stage and
no independent statistical magnitude.
"""
from __future__ import annotations

import numpy as np

from ..faces import aperture


def aperture_gain(state) -> np.ndarray:
    """Complex one-metre gain of every mode, per unit physical velocity."""
    gain = np.zeros(len(state.modes), dtype=complex)
    groups: dict[tuple, list[int]] = {}
    for index, row in enumerate(state.modes):
        if row.face is None:
            continue
        groups.setdefault(row.face.surface, []).append(index)
    for indices in groups.values():
        face = state.modes[indices[0]].face
        rows = [(state.modes[index].face.order,
                 float(state.f[index]), float(state.mass[index]))
                for index in indices]
        local = aperture(face, rows).gain_modal()
        gain[indices] = local * np.sqrt(state.mass[indices])
    return gain
