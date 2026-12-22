"""Scene-side point drive: the weights and coupling a family's pickup uses.

An assembled bank is unit modal mass, so its pressure is ``pickup*gain``.
The body resonator instead states a physical pickup and a gain scaled by
``sqrt(mass)``, and the two conventions meet when a scene's point drive is
``phi * port_factor * sqrt(weight / local_mass)``: the mass then cancels
between the pickup and the aperture's own ``1/sqrt(mass)``, and the
assembled pressure equals the body bank's.

The weight rules are the families' own, copied from ``body/body_modes.py``:
the block's Weyl taper and transit band, the sphere's ``1/order``, the
shell's circumferential coherence and the cap's axisymmetric breath. They
are stated here as rules over the modes an element builds, so a scene does
not restate a frequency table.
"""
from __future__ import annotations

import numpy as np

from ...core.constants import AUDIO_BAND_HZ
from ..face_value import value as face_value
from ..faces import aperture as face_aperture
from .assembly_radiation import _redirect
import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en
from .drive_profile import DriveProfile


def _order(face, rule):
    if rule not in ("order", "shell"):
        return 1
    if face is None or not face.order:
        return 1
    return face.order[0]


def _weights(profile, labels, faces, frequencies, limit):
    if not len(faces):
        return np.empty(0)
    rule = profile.weight_rule
    params = [profile.taper_hz, profile.transit_corner_hz or 0.,
              1 if profile.resolved_contact else 3, profile.axial_share,
              profile.axisymmetric_weight or 0., rule == "block",
              rule == "shell", limit]
    modes = [(hz, label == profile.taper_label, label == "axisymmetric",
              label == "shell", _order(face, rule))
             for hz, label, face in zip(frequencies, labels, faces)]
    return en.run(822, params, len(modes), modes)


def raw_weights(profile: DriveProfile, labels, faces,
                frequencies: np.ndarray) -> np.ndarray:
    return _weights(profile, labels, faces, frequencies, 0.)


def mode_weights(profile: DriveProfile, labels, faces,
                 frequencies: np.ndarray) -> np.ndarray:
    return _weights(profile, labels, faces, frequencies, AUDIO_BAND_HZ)


def _audible(frequencies: np.ndarray) -> np.ndarray:
    values = np.asarray(frequencies, dtype=float)
    return (values > 0.0) & (values <= AUDIO_BAND_HZ)


def point_coupling(profile: DriveProfile, weights: np.ndarray) -> np.ndarray:
    """The port coupling a unit pickup carries on every mode."""
    return en.coupling(weights, profile.local_mass_kg, profile.port_factor)


def point_maps(ports, faces, coupling: np.ndarray) -> dict[str, np.ndarray]:
    """One point port's row per mode, as the body's coherent pickup."""
    maps = {}
    for port in ports:
        shape = np.asarray([
            0.0 if face is None else face_value(face, port.position)
            for face in faces
        ], dtype=float)
        maps[port.id] = en.scaled(shape, coupling)
    return maps


def aperture_rows(faces, frequencies: np.ndarray,
                  masses: np.ndarray) -> list:
    """The aperture rows a family's modes state: order, frequency, mass."""
    return [
        (face.order if face is not None else (), float(frequency),
         float(mass))
        for face, frequency, mass in zip(faces, frequencies, masses)
    ]


class GroupedAperture:
    """One aperture per radiating surface, over the coordinates it carries.

    A body whose modes move different faces (a block's bending, axial and
    torsional families) radiates each of them from its own surface. The
    assembly's single-aperture contract still holds: ``gain_at`` answers one
    gain per coordinate, so the compiler keeps reading one object. Only the
    audible rows enter an aperture, because that is the mode list the body
    bank states and the quadrature reads it.
    """

    def __init__(self, groups, size: int) -> None:
        self.groups = tuple(groups)
        self.size = int(size)

    def gain_at(self, frequency_hz: float) -> np.ndarray:
        out = np.zeros(self.size, dtype=complex)
        for indices, aperture in self.groups:
            local = aperture.gain_at(frequency_hz)
            for position, index in enumerate(indices):
                out[index] = local[position]
        return out

    def with_receiver(self, receiver) -> GroupedAperture | None:
        """Redirect every group, or decline if any group is fixed."""
        groups = []
        for indices, aperture in self.groups:
            redirected = _redirect(aperture, receiver)
            if redirected is None:
                return None
            groups.append((indices, redirected))
        return GroupedAperture(groups, self.size)


def grouped_aperture(faces, frequencies: np.ndarray,
                     masses: np.ndarray) -> GroupedAperture:
    """Project every audible mode onto the surface it actually moves."""
    values = np.asarray(frequencies, dtype=float)
    masses = np.asarray(masses, dtype=float)
    groups = _surface_groups(faces, values)
    built = []
    for indices, face in groups.values():
        rows = aperture_rows(
            [faces[index] for index in indices], values[indices],
            masses[indices],
        )
        built.append((indices, face_aperture(face, rows)))
    return GroupedAperture(built, len(faces))


def _surface_groups(faces, values):
    groups = {}
    for index in np.flatnonzero(_audible(values)):
        face = faces[index]
        if face is None:
            continue
        indices, _ = groups.setdefault(face.surface, ([], face))
        indices.append(int(index))
    return groups


def transit_corner_hz(mat, dims) -> float:
    """The transverse transit band a thin body's mobility falls away above."""
    params = [mat.wave_speed_m_s, max(dims), mat.poisson]
    return float(en.run(823, params, 1, [])[0])
