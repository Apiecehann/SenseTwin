"""One complex radiation gain and one radiated power per mode.

Every compiled mode names a physical surface, so its pressure is the one
retarded Rayleigh integral of that surface. A face with a second side also
reports the power that integral radiates over a solid angle; a one-sided face
reports its receiving pressure squared, which is the same value it always
had.
"""
from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import numpy as np

from ...core.constants import C_AIR, PI
from ..faces import aperture
from ..sided_kernel import power_spec


class Radiation(NamedTuple):
    """A mode's one-metre gain and the power its face radiates."""

    gain: np.ndarray
    power: np.ndarray


def aperture_radiation(state) -> Radiation:
    """Complex one-metre gain and radiated power of every mode."""
    gain = np.zeros(len(state.modes), dtype=complex)
    power = np.zeros(len(state.modes))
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
        gained = local * np.sqrt(state.mass[indices])
        gain[indices] = gained
        power[indices] = _mode_power(face, rows, gained,
                                     state.mass[indices])
    return Radiation(gain, power)


def _mode_power(face, rows, gained, mass) -> np.ndarray:
    """The face's solid-angle power, or the receiving value when one-sided."""
    spectral = _radiated_power(face, rows)
    return np.abs(gained) ** 2 if spectral is None else spectral * mass


def _radiated_power(face, rows) -> np.ndarray | None:
    """Weighted mean of ``|g|^2`` over the directions the face radiates into.

    The mean is taken in the far field, not at the receiving microphone. A
    free plate's one-metre field is dominated by its near field below a few
    tens of hertz, where the reactive dipole term is far larger than the
    radiated one, so the receiving pressure cannot give the radiated power.
    """
    spec = power_spec(face.back)
    if spec is None:
        return None
    directions, weights = spec
    distance = _far_field_m(face, rows)
    total = np.zeros(len(rows))
    for direction, weight in zip(directions, weights):
        receiver = tuple(distance * value for value in direction)
        local = aperture(replace(face, receiver=receiver), rows).gain_modal()
        total += weight * np.abs(local * distance) ** 2
    return total


def _far_field_m(face, rows) -> float:
    """A distance beyond the Rayleigh distance of the face's highest mode."""
    span = max(float(value) for value in face.dims[:2])
    highest = max(float(row[1]) for row in rows)
    rayleigh = (2.0 * PI * highest / C_AIR) * span * span / PI
    return max(4.0, rayleigh)
