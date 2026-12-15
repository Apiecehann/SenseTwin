"""Coherent and fallback radiation projection for assembled components."""
from __future__ import annotations

from copy import copy

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ..body.gains import _far_field_m
from ..sided_kernel import (
    FULL_DIRECTIONS,
    FULL_WEIGHTS,
    power_spec,
)
from .model import ComponentModel


def _fallback_amplitude(component: ComponentModel) -> np.ndarray:
    return np.sqrt(
        AIR_IMPEDANCE / (4.0 * PI)
        * np.maximum(component.radiation_resistance, 0.0)
    )


def _project(aperture, block: np.ndarray,
             frequencies: np.ndarray) -> np.ndarray:
    out = np.empty(len(frequencies), dtype=complex)
    for index, frequency in enumerate(frequencies):
        gain = aperture.gain_at(float(frequency))
        out[index] = np.dot(block[:, index], gain)
    return out


def _track(aperture, frequencies, receivers):
    """Absolute-phase coordinate gains, or None for an unknown wrapper."""
    from ..radiation_track import project_aperture_track

    def fixed(times):
        return np.broadcast_to(receivers, (len(times), 3))

    try:
        return project_aperture_track(
            aperture, frequencies, receivers, fixed, 1.0)
    except ValueError as error:
        if str(error).startswith("spatial mode does not support "):
            return None
        raise


def _reference_receiver(aperture):
    from ..aperture_pose import PosedAperture, default_receiver

    if isinstance(aperture, PosedAperture):
        return aperture.reference_receiver
    return default_receiver(aperture)


def _project_receiving(aperture, block, frequencies):
    """Batch the reference receiver, retaining gain_at's one-metre phase."""
    if not len(frequencies):
        return _project(aperture, block, frequencies)
    from .drive_calibration import GroupedAperture

    if isinstance(aperture, GroupedAperture):
        return _project(aperture, block, frequencies)
    try:
        receiver = _reference_receiver(aperture)
    except (TypeError, ValueError):
        return _project(aperture, block, frequencies)
    projected = _track(aperture, frequencies, receiver[None, :])
    if projected is None:
        return _project(aperture, block, frequencies)
    wave = 2.0 * PI * frequencies / C_AIR
    gains = projected[:, 0, :] * np.exp(1j * wave)[:, None]
    receiving = np.einsum("fc,cf->f", gains, block)
    return _refine_cancelled_gains(
        aperture, block, frequencies, projected[:, 0, :], receiving)


def _refine_cancelled_gains(aperture, block, frequencies, projected,
                            receiving):
    """Keep scalar reference values for cancellation-sensitive near zeros."""
    scale = np.sum(np.abs(projected) * np.abs(block.T), axis=1)
    tolerance = 64.0 * np.finfo(float).eps * np.maximum(scale, 1.0)
    sensitive = np.abs(receiving) <= tolerance
    for index in np.flatnonzero(sensitive):
        receiving[index] = np.dot(
            block[:, index], aperture.gain_at(float(frequencies[index])))
    return receiving


def _component_radiation(component: ComponentModel, block: np.ndarray,
                          frequencies: np.ndarray) -> np.ndarray:
    aperture = getattr(component, "aperture", None)
    if aperture is None:
        return block.T @ _fallback_amplitude(component)
    return _project_receiving(aperture, block, frequencies)


def _component_face(component: ComponentModel):
    return next((face for face in component.faces if face is not None), None)


def _face_spec(face):
    return None if face is None else power_spec(face.back)


def _spectral_face(component: ComponentModel):
    """The component's stated far-field direction set, when it has one."""
    for face in component.faces:
        if _face_spec(face) is not None:
            return face
    return None


def _direction_set(faces):
    """Use the first spectral declaration, or FULL when none is stated.

    Mixed blocked/free components have no rigorous common acoustic domain.
    Their explicit policy is the first spectral component's declared set in
    component order; this is not a claim that both share that environment.
    """
    for face in faces:
        spec = _face_spec(face)
        if spec is not None:
            return spec
    return FULL_DIRECTIONS, FULL_WEIGHTS


def _redirect_receiver(aperture, receiver):
    if hasattr(aperture, "with_receiver"):
        return aperture.with_receiver(receiver)
    if hasattr(aperture, "receiver"):
        out = copy(aperture)
        out.receiver = np.asarray(receiver, dtype=float)
        return out
    return None


def _redirect_surface(aperture, receiver):
    if not hasattr(aperture, "surface"):
        return None
    surface = _redirect(aperture.surface, receiver)
    if surface is None:
        return None
    out = copy(aperture)
    out.surface = surface
    return out


def _redirect(aperture, receiver):
    """A live aperture at a far-field receiver, or None for a fixed preset."""
    redirected = _redirect_receiver(aperture, receiver)
    return (redirected if redirected is not None else
            _redirect_surface(aperture, receiver))


def _far_field_distance(faces, frequencies: np.ndarray) -> float:
    """One common far-field receiver distance for coherent components."""
    highest = float(np.max(frequencies, initial=1.0))
    rows = [((), highest, 1.0)]
    distances = [
        _far_field_m(face, rows) if face is not None else 4.0
        for face in faces
    ]
    return max(distances, default=4.0)


def _directional_total(apertures, blocks, receiving, receiver,
                        distance, frequencies):
    total = np.zeros(len(frequencies), dtype=complex)
    for aperture, block, local in zip(apertures, blocks, receiving):
        redirected = _redirect(aperture, receiver)
        contribution = (local if redirected is None else
                        _project(redirected, block, frequencies) * distance)
        total += contribution
    return total


def _project_directions(aperture, block, receivers, distance, frequencies):
    projected = _track(aperture, frequencies, receivers)
    if projected is None:
        return None
    wave = 2.0 * PI * frequencies / C_AIR
    projected *= distance * np.exp(1j * wave)[:, None, None]
    return np.einsum("fsc,cf->fs", projected, block).T


def _directional_contribution(aperture, block, local, receivers, distance,
                              frequencies):
    if not len(receivers) or _redirect(aperture, receivers[0]) is None:
        return local
    return _project_directions(
        aperture, block, receivers, distance, frequencies)


def _directional_totals(apertures, blocks, receiving, receivers, distance,
                        frequencies):
    """Project every direction at once, or request the scalar fallback."""
    total = np.zeros((len(receivers), len(frequencies)), dtype=complex)
    for aperture, block, local in zip(apertures, blocks, receiving):
        contribution = _directional_contribution(
            aperture, block, local, receivers, distance, frequencies)
        if contribution is None:
            return None
        total += contribution
    return total


def radiation_metrics(components: list[ComponentModel],
                      offsets: dict[str, int], vectors: np.ndarray,
                      frequencies: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Receiving gain and coherent mean squared far-field magnitude."""
    blocks = []
    apertures = []
    receiving = []
    faces = []
    spectral_faces = []
    for component in components:
        start = offsets[component.element_id]
        size = component.M.shape[0]
        block = vectors[start:start+size]
        blocks.append(block)
        apertures.append(getattr(component, "aperture", None))
        receiving.append(_component_radiation(component, block, frequencies))
        faces.append(_component_face(component))
        spectral_faces.append(_spectral_face(component))
    gain = np.sum(receiving, axis=0)
    directions, weights = _direction_set(spectral_faces)
    distance = _far_field_distance(faces, frequencies)
    receivers = distance * np.asarray(directions)
    totals = _directional_totals(
        apertures, blocks, receiving, receivers, distance, frequencies)
    if totals is None:
        totals = np.asarray([
            _directional_total(
                apertures, blocks, receiving, receiver, distance, frequencies)
            for receiver in receivers
        ])
    weights = np.asarray(weights)
    mean = np.sum(weights[:, None] * np.abs(totals) ** 2, axis=0)
    return gain, mean


def radiation_gain(components: list[ComponentModel], offsets: dict[str, int],
                   vectors: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """Coherent complex one-metre gain of every assembled mode."""
    return radiation_metrics(components, offsets, vectors, frequencies)[0]
