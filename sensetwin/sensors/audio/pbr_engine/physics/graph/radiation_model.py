"""Build listener projectors from assembled component radiation records."""
from __future__ import annotations

import numpy as np

from .assembly_radiation import _fallback_amplitude
from .model import ComponentModel

_ORIGIN = (0.0, 0.0, 0.0)


def _face_anchor(component: ComponentModel, element):
    """A stated radiating-face centre, never an implicit body origin."""
    stated = _stated_face_anchor(component)
    if stated is not None:
        return stated
    return _element_anchor(element)


def _stated_face_anchor(component: ComponentModel):
    for face in component.faces:
        position = _face_position(face)
        if position is not None:
            return position
    return None


def _face_position(face):
    if face is None or face.position == _ORIGIN:
        return None
    return tuple(face.position)


def _element_anchor(element):
    position = getattr(element, "group_face_position", None)
    if position is None:
        position = getattr(element, "face_position", _ORIGIN)
    return tuple(position) if position != _ORIGIN else None


def _fallback_anchor(component: ComponentModel, element):
    """The compact fallback origin stated by its face or element."""
    return _face_anchor(component, element)


def assembly_radiation_source(components: list[ComponentModel],
                              offsets: dict[str, int],
                              vectors: np.ndarray,
                              frequencies: np.ndarray,
                              elements=()) -> AssemblyRadiationSource:
    """Retain each assembled mode block and its component's projector.

    A missing anchor is accepted while constructing legacy one-metre banks.
    Spatial projection rejects it when a nonzero fallback actually needs a
    source position, so old compiled values remain unchanged.
    """
    from ..listener import AssemblyRadiationSource
    by_id = ({element.id: element for element in elements}
             if elements else {})
    apertures = []
    blocks = []
    amplitudes = []
    anchors = []
    keys = []
    for component in components:
        start = offsets[component.element_id]
        size = component.M.shape[0]
        apertures.append(getattr(component, "aperture", None))
        blocks.append(vectors[start:start + size])
        amplitudes.append(_fallback_amplitude(component))
        element = by_id.get(component.element_id)
        anchors.append(_fallback_anchor(component, element))
        keys.append(element)
    return AssemblyRadiationSource(
        apertures=tuple(apertures),
        offsets=dict(offsets),
        blocks=tuple(blocks),
        frequencies=np.asarray(frequencies, dtype=float),
        fallback_amplitudes=tuple(amplitudes),
        anchors=tuple(anchors),
        mode_count=vectors.shape[1],
        component_keys=tuple(keys),
    )
