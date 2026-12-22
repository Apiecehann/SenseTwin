"""Rectangular beam element: bending or axial modes of a 1-D member."""
from __future__ import annotations

import math

import numpy as np

import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en

from ...core.constants import AUDIO_BAND_HZ
from ...material.si.catalog import resolve_si_material
from ..faces import aperture as face_aperture
from ..faces import beam
from ..modal.shapes import (
    AXIAL_FACTOR, BENDING_ROOTS, beam_mean_square, beam_shape,
)
from .inertia import mass_inertia
from .model import ComponentModel
from .parallel_damping import with_parallel_damping
from .spec import ElementSpec

_CLAMPED_BEND_LOSS = 0.04


def _point_map(port, length: float, boundary: str, basis: str,
               masses: np.ndarray) -> np.ndarray:
    x = min(max(0.5 + port.position[0] / length, 0.0), 1.0)
    column = [beam_shape(x, boundary, basis, index)
              / math.sqrt(masses[index]) for index in range(masses.size)]
    return np.asarray(column, dtype=float)[:, None]


def _bending_frequencies(mat, length: float,
                         height: float, boundary: str) -> np.ndarray:
    roots = BENDING_ROOTS[boundary]
    params = [mat.wave_speed_m_s, height, length]
    return en.run(846, params, len(roots), roots)


def _axial_frequency(mat, length: float, boundary: str) -> float:
    return mat.wave_speed_m_s / (AXIAL_FACTOR[boundary] * length)


def _modal_masses(mass: float, boundary: str, basis: str,
                  count: int) -> np.ndarray:
    factor = beam_mean_square(boundary, basis)
    return np.full(count, mass*factor)


def _damping(mat, frequencies: np.ndarray, basis: str,
             boundary: str) -> np.ndarray:
    held = basis == "bending" and boundary == "clamped"
    loss = _CLAMPED_BEND_LOSS if held else 0.
    return en.damping(mat, frequencies, loss)


def _radiation(frequencies: np.ndarray, area: float) -> np.ndarray:
    return en.radiation(frequencies, area)


def build_beam(spec: ElementSpec) -> ComponentModel:
    """Compile a rectangular beam into bending or axial coordinates."""
    mat = resolve_si_material(spec.material)
    length, width, height = spec.dims_m
    mass = mat.density_kg_m3 * length * width * height
    if spec.beam_basis == "bending":
        frequencies = _bending_frequencies(
            mat, length, height, spec.boundary
        )
        labels = tuple("beam_bend" for _ in frequencies)
    else:
        frequencies = np.asarray([
            _axial_frequency(mat, length, spec.boundary)
        ])
        labels = ("beam_axial",)
    masses = _modal_masses(mass, spec.boundary, spec.beam_basis,
                           frequencies.size)
    count = min(spec.max_modes, frequencies.size)
    order = np.argsort(frequencies, kind="stable")[:count]
    audible = order[frequencies[order] <= AUDIO_BAND_HZ]
    # A beam with no audible mode still states what it computed; the assembler
    # decides which coordinates are in band and reports the rest.
    order = audible if audible.size else order
    maps = {
        port.id: _point_map(
            port, length, spec.boundary, spec.beam_basis, masses
        )[order]
        for port in spec.ports
    }
    area = 2.0 * (width + height) * length
    rows = [((int(index),), float(frequencies[index]),
             float(masses[index])) for index in order]
    face = beam((length, width, height), (), spec.boundary,
                spec.beam_basis)
    aperture = face_aperture(face, rows)
    return ComponentModel(
        element_id=spec.id,
        kind="beam",
        M=np.eye(order.size),
        K=en.stiffness(frequencies[order]),
        damping_eta=with_parallel_damping(
            spec, _damping(mat, frequencies[order], spec.beam_basis,
                           spec.boundary),
            frequencies[order], masses[order],
        ),
        port_maps=maps,
        radiation_resistance=_radiation(frequencies[order], area),
        labels=tuple(labels[index] for index in order),
        material=mat,
        total_mass_kg=mass,
        aperture=aperture,
        faces=tuple(
            beam((length, width, height), (int(index),), spec.boundary,
                 spec.beam_basis)
            for index in order
        ),
        modal_inertia=tuple(mass_inertia(masses[index]) for index in order),
    )
