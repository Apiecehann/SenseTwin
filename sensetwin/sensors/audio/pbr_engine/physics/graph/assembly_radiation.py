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
from ..radiation_warp import flush_nodes, node_batch


def _fallback_amplitude(component: ComponentModel) -> np.ndarray:
    resistance = np.asarray(component.radiation_resistance)
    if np.any(resistance < 0.0):
        raise ValueError("Radiation resistance must be nonnegative")
    return np.sqrt(AIR_IMPEDANCE / (4.0 * PI) * resistance)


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


def _receiving_projection(component, block, frequencies):
    """Return one raw coordinate projection or an already-final fallback."""
    aperture, fallback, receiver = _receiving_fallback(
        component, block, frequencies)
    if fallback is not None:
        return None, fallback
    projected = _track(aperture, frequencies, receiver[None, :])
    if projected is None:
        return None, _project(aperture, block, frequencies)
    return (aperture, block, frequencies, projected), None


def _receiving_fallback(component, block, frequencies):
    aperture = getattr(component, "aperture", None)
    fallback = _scalar_receiving(component, aperture, block, frequencies)
    if fallback is not None:
        return aperture, fallback, None
    try:
        receiver = _reference_receiver(aperture)
    except (TypeError, ValueError):
        return aperture, _project(aperture, block, frequencies), None
    return aperture, None, receiver


def _scalar_receiving(component, aperture, block, frequencies):
    if aperture is None:
        return block.T @ _fallback_amplitude(component)
    from .drive_calibration import GroupedAperture

    if not len(frequencies) or isinstance(aperture, GroupedAperture):
        return _project(aperture, block, frequencies)
    return None


def _finish_receiving(projection):
    if projection is None:
        return None
    aperture, block, frequencies, projected = projection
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


def _directional_projection(aperture, block, receivers, frequencies):
    """Return a raw projection, a final local value, or a fallback request."""
    if not len(receivers) or _redirect(aperture, receivers[0]) is None:
        return aperture, block, None, False
    return aperture, block, _track(
        aperture, frequencies, receivers), True


def _finish_direction(projection, local, distance, frequencies):
    aperture, block, projected, tracked = projection
    if not tracked:
        return local
    if projected is None:
        return None
    wave = 2.0 * PI * frequencies / C_AIR
    projected *= distance * np.exp(1j * wave)[:, None, None]
    return np.einsum("fsc,cf->fs", projected, block).T


@node_batch()
def radiation_metrics(components: list[ComponentModel],
                      offsets: dict[str, int], vectors: np.ndarray,
                      frequencies: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Receiving gain and coherent mean squared far-field magnitude."""
    apertures, blocks, projections, faces, spectral_faces = _metric_inputs(
        components, offsets, vectors, frequencies)
    directions, weights = _direction_set(spectral_faces)
    distance = _far_field_distance(faces, frequencies)
    receivers = distance * np.asarray(directions)
    directional = [_directional_projection(
        aperture, block, receivers, frequencies)
        for aperture, block in zip(apertures, blocks)]
    flush_nodes()
    receiving = [fallback if projection is None else _finish_receiving(
        projection) for projection, fallback in projections]
    gain = np.sum(receiving, axis=0)
    totals = _metric_totals(
        apertures, blocks, receiving, directional, receivers, distance,
        frequencies)
    weights = np.asarray(weights)
    mean = np.sum(weights[:, None] * np.abs(totals) ** 2, axis=0)
    return gain, mean


def _metric_inputs(components, offsets, vectors, frequencies):
    blocks = []
    apertures = []
    projections = []
    faces = []
    spectral_faces = []
    for component in components:
        start = offsets[component.element_id]
        size = component.M.shape[0]
        block = vectors[start:start+size]
        blocks.append(block)
        apertures.append(getattr(component, "aperture", None))
        projections.append(_receiving_projection(
            component, block, frequencies))
        faces.append(_component_face(component))
        spectral_faces.append(_spectral_face(component))
    return apertures, blocks, projections, faces, spectral_faces


def _metric_totals(apertures, blocks, receiving, directional, receivers,
                   distance, frequencies):
    contributions = [_finish_direction(item, local, distance, frequencies)
                     for item, local in zip(directional, receiving)]
    if any(item is None for item in contributions):
        totals = np.asarray([
            _directional_total(
                apertures, blocks, receiving, receiver, distance, frequencies)
            for receiver in receivers
        ])
    else:
        totals = np.zeros((len(receivers), len(frequencies)), dtype=complex)
        for contribution in contributions:
            totals += contribution
    return totals


def radiation_gain(components: list[ComponentModel], offsets: dict[str, int],
                   vectors: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """Coherent complex one-metre gain of every assembled mode."""
    return radiation_metrics(components, offsets, vectors, frequencies)[0]
