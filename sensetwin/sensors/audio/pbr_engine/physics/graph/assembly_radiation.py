"""Coherent and fallback radiation projection for assembled components."""
from __future__ import annotations

from copy import copy

import numpy as np

from .numeric_radiation import (
    amplitude as native_amplitude, coherent as native_coherent,
    power as native_power, project as native_project,
    receivers as native_receivers,
)
from ..sided_kernel import (
    FULL_DIRECTIONS,
    FULL_WEIGHTS,
    power_spec,
)
from .model import ComponentModel
from ..radiation_warp import flush_nodes, node_batch


def _fallback_amplitude(component: ComponentModel) -> np.ndarray:
    return native_amplitude(np.asarray(component.radiation_resistance))


def _project(aperture, block, frequencies, distance=1.):
    if not len(frequencies):
        return np.empty(0, complex)
    gains = np.asarray([aperture.gain_at(float(f)) for f in frequencies])
    values, _ = native_project(
        block, frequencies, gains[:, None, :], distance)
    return values[:, 0]


def _track(aperture, frequencies, receivers, effective=None):
    """Absolute-phase coordinate gains, or None for an unknown wrapper."""
    from ..radiation_track import project_aperture_track

    def fixed(times):
        return np.broadcast_to(receivers, (len(times), 3))

    try:
        return project_aperture_track(
            aperture, frequencies, receivers, fixed, 1.0,
            effective_modes=effective)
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
    from .large_aperture import project_large, receiving

    projected = project_large(receiving, aperture, block,
                              frequencies, receiver)
    if projected is not None:
        return None, projected
    return _raw_projection(aperture, block, frequencies, receiver)


def _raw_projection(aperture, block, frequencies, receiver):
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
        gains = np.broadcast_to(
            _fallback_amplitude(component), (len(frequencies), 1, len(block)))
        return native_project(block, frequencies, gains)[0][:, 0]
    from .drive_calibration import GroupedAperture

    if not len(frequencies) or isinstance(aperture, GroupedAperture):
        return _project(aperture, block, frequencies)
    return None


def _finish_receiving(projection):
    if projection is None:
        return None
    aperture, block, frequencies, projected = projection
    values, sensitive = native_project(
        block, frequencies, projected, phase=True)
    # Re-evaluate cancellation-sensitive gains in the scalar aperture.
    mask = sensitive[:, 0] & np.any(block != 0, axis=0)
    if mask.any():
        values[mask, 0] = _project(
            aperture, block[:, mask], frequencies[mask])
    return values[:, 0]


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
    return native_receivers(faces, frequencies, ())[0]


def _directional_total(apertures, blocks, receiving, receiver,
                        distance, frequencies):
    parts = []
    for aperture, block, local in zip(apertures, blocks, receiving):
        redirected = _redirect(aperture, receiver)
        parts.append(local if redirected is None else
                     _project(redirected, block, frequencies, distance))
    return native_coherent(parts)


def _directional_projection(aperture, block, receivers, frequencies):
    """Return a raw projection, a final local value, or a fallback request."""
    if not len(receivers) or _redirect(aperture, receivers[0]) is None:
        return aperture, block, None, False
    from .large_aperture import directional, project_large

    result = project_large(directional, aperture, block, frequencies,
                           receivers)
    if result is not None:
        return aperture, np.ones((1, len(frequencies))), result, True
    return aperture, block, _track(
        aperture, frequencies, receivers), True


def _finish_direction(projection, local, distance, frequencies):
    aperture, block, projected, tracked = projection
    if not tracked:
        return local
    if projected is None:
        return None
    return native_project(
        block, frequencies, projected, distance, phase=True)[0].T


@node_batch()
def radiation_metrics(components: list[ComponentModel],
                      offsets: dict[str, int], vectors: np.ndarray,
                      frequencies: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Receiving gain and coherent mean squared far-field magnitude."""
    # Tile the frequency axis only. Keep one far-field distance for every
    # tile, including those containing just the slowest resonances.
    tile = max(1, (512 * 512) // max(1, len(vectors)))
    windows = np.array_split(np.arange(len(frequencies)),
                             max(1, int(np.ceil(len(frequencies) / tile))))
    result = [_window(components, offsets, vectors[:, subset],
                      frequencies[subset], frequencies)
              for subset in windows]
    return tuple(np.concatenate(parts) for parts in zip(*result))


def _window(components, offsets, vectors, frequencies, spectrum):
    apertures, blocks, projections, faces, spectral_faces = _metric_inputs(
        components, offsets, vectors, frequencies)
    directions, weights = _direction_set(spectral_faces)
    distance, receivers = native_receivers(faces, spectrum, directions)
    directional = [_directional_projection(
        aperture, block, receivers, frequencies)
        for aperture, block in zip(apertures, blocks)]
    flush_nodes()
    receiving = [fallback if projection is None else _finish_receiving(
        projection) for projection, fallback in projections]
    gain = native_coherent(receiving)
    totals = _metric_totals(
        apertures, blocks, receiving, directional, receivers, distance,
        frequencies)
    return gain, native_power(weights, totals)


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
        shape = (len(receivers), len(frequencies))
        totals = native_coherent(
            [np.broadcast_to(item, shape) for item in contributions])
    return totals


def radiation_gain(components: list[ComponentModel], offsets: dict[str, int],
                   vectors: np.ndarray,
                   frequencies: np.ndarray) -> np.ndarray:
    """Coherent complex one-metre gain of every assembled mode."""
    return radiation_metrics(components, offsets, vectors, frequencies)[0]
