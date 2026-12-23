"""Thin rod element: bending and axial modes of a wire or cylinder."""
from __future__ import annotations

import numpy as np

import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en

from ...material.si.catalog import resolve_si_material
from ...core.constants import PI
from ..modal.shapes import cosine_shape
from ..modal.convergence import family_order
from .inertia import mass_inertia
from .model import ComponentModel
from .rod_vector import build_vector_rod
from .spec import ElementSpec
from ..faces import cosine_rod, disk_pair
from ..radiation import PlateAperture

from ..modal.families import rod_orders
_FIXED_END_LOSS = 0.035


def _frequencies(mat, length: float, diameter: float, orders):
    params = [length, diameter, mat.wave_speed_m_s]
    return en.run(820, params, orders.size + 1, [])


def _damping(mat, frequencies: np.ndarray, boundary: str) -> np.ndarray:
    loss = _FIXED_END_LOSS if boundary == "clamped" else 0.
    return en.damping(mat, frequencies, loss)


def _radiation(frequencies: np.ndarray, masses: np.ndarray,
               area: float) -> np.ndarray:
    return en.radiation(frequencies, area, masses)


def build_rod(spec: ElementSpec) -> ComponentModel:
    """Compile a scalar thin rod or vector free cylinder."""
    if spec.vector_traction:
        return build_vector_rod(spec, _damping)
    mat = resolve_si_material(spec.material)
    length, diameter, _ = spec.dims_m
    mass = mat.density_kg_m3 * PI * (diameter / 2.0) ** 2 * length
    orders = rod_orders(length, diameter)
    frequencies = _frequencies(mat, length, diameter, orders)
    masses = np.full(frequencies.size, mass / 2.0)
    labels = (("rod_bend",) * orders.size + ("rod_axial",))
    order = family_order(frequencies, spec.max_modes)
    count = len(order)
    mapping = en.coupling(np.r_[1 / orders, 1.], masses)[:, None]
    maps = {port.id: mapping[order] for port in spec.ports}
    rows = [
        (int(index), 0, float(frequencies[index]),
         float(masses[index]))
        for index in order
    ]

    def shape(points, mode_index, _):
        # The aperture grid is centred on the rod, so the normalized position
        # is 1/2 + x/L rather than a clipped x/L.
        x = np.clip(0.5 + points[:, 0] / length, 0.0, 1.0)
        if mode_index < orders.size:
            return cosine_shape(int(orders[mode_index]), x, 1.0)
        return np.cos(PI * x)

    aperture = PlateAperture(
        (length, diameter, diameter), rows,
        lambda points, m, n: shape(points, m, n),
    )
    return ComponentModel(
        element_id=spec.id,
        kind="rod",
        M=np.eye(count),
        K=en.stiffness(frequencies[order]),
        damping_eta=_damping(mat, frequencies, spec.boundary)[order],
        port_maps=maps,
        radiation_resistance=_radiation(
            frequencies, masses, PI * diameter * length
        )[order],
        labels=tuple(labels[index] for index in order),
        material=mat,
        total_mass_kg=mass,
        aperture=aperture,
        faces=tuple(
            cosine_rod(length, diameter, int(index + 1))
            if index < orders.size
            else disk_pair(diameter / 2.0, length)
            for index in order
        ),
        modal_inertia=tuple(mass_inertia(masses[index]) for index in order),
    )
