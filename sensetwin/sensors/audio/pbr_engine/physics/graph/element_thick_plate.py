"""Thick plate element: tread bending and surface-wave families."""
from __future__ import annotations

import numpy as np

import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en

from ...material.si.catalog import resolve_si_material
from ..faces import aperture as face_aperture
from ..faces import cosine_tread
from ..modal.convergence import family_order
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

from ..modal.families import tread_orders


def _families(mat, length: float, thickness: float):
    orders = tread_orders(length, thickness, mat.poisson)
    params = [length, thickness, mat.wave_speed_m_s, mat.poisson]
    frequencies = en.run(821, params, 2*orders.size, [])
    labels = tuple(
        label for _ in orders for label in ("tread_bend", "surface_wave")
    )
    return frequencies, labels, thickness / length


def _damping(mat, frequencies: np.ndarray, ratio: float,
             boundary: str) -> np.ndarray:
    loss = min(.15, ratio) if boundary == "clamped" else 0.
    return en.damping(mat, frequencies, loss, ratio=ratio)


def _radiation(frequencies: np.ndarray, masses: np.ndarray,
               area: float) -> np.ndarray:
    return en.radiation(frequencies, area, masses)


def build_thick_plate(spec: ElementSpec) -> ComponentModel:
    """Compile a thick plate into tread bending and surface waves."""
    mat = resolve_si_material(spec.material)
    length, width, _ = spec.dims_m
    thickness = spec.thickness_m
    mass = mat.density_kg_m3 * length * width * thickness
    frequencies, labels, ratio = _families(mat, length, thickness)
    masses = np.full(frequencies.size, mass / 2.0)
    order = family_order(frequencies, spec.max_modes)
    count = len(order)
    n = np.arange(len(masses)) // 2 + 1
    mapping = en.coupling(1 / n**2, masses)[:, None]
    maps = {port.id: mapping[order] for port in spec.ports}

    rows = [((int(index//2 + 1),), float(frequencies[index]),
             float(masses[index])) for index in order]
    aperture = face_aperture(cosine_tread(length, width), rows)
    return ComponentModel(
        element_id=spec.id,
        kind="thick_plate",
        M=np.eye(count),
        K=en.stiffness(frequencies[order]),
        damping_eta=_damping(
            mat, frequencies, ratio, spec.boundary
        )[order],
        port_maps=maps,
        radiation_resistance=_radiation(
            frequencies, masses, length * width
        )[order],
        labels=tuple(labels[index] for index in order),
        material=mat,
        total_mass_kg=mass,
        aperture=aperture,
        faces=tuple(
            cosine_tread(length, width, int(index // 2 + 1))
            for index in order
        ),
        modal_inertia=tuple(mass_inertia(masses[index]) for index in order),
    )
