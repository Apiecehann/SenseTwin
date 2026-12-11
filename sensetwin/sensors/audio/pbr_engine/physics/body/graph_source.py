"""The authoritative scene a body compiles from.

The scene layer owns the mode set. This module turns a body's state into its
context and reads the facts the compiled scene states beyond its modes, so no
body stage has to read this body's shape name or know which template builds it.
"""
from __future__ import annotations

from typing import NamedTuple

from ...core.constants import PI


class SceneMode(NamedTuple):
    """One compiled scene mode, in the coordinates a body row needs."""

    element_id: str
    label: str
    hz: float
    face: object
    mass_kg: float
    wavenumbers: tuple[float, float] | None


def _context(state):
    """The scene layer's view of one body being compiled."""
    from ..graph import body_scene

    return body_scene.BodyContext(
        geom=state.geom,
        mat=state.mat,
        points=body_scene.contact_points(state.geom, state.strike_points),
        support_table=state.support_table,
        contact_load=state.contact_load,
        resolved_contact=state.resolved_contact,
        strike_radii=state.strike_radii,
        contact_radius_m=state.contact_radius_m,
        structural_damping_scale=state.structural_damping_scale,
    )


def matched_rule(state):
    """The bucket table's rule for this body."""
    from ..graph import body_scene

    return body_scene.match_rule(_context(state))


def scene_assembly(state):
    """The compiled scene that owns this body's mode set."""
    from ..graph import body_scene, compile_assembly

    return compile_assembly(body_scene.body_spec(_context(state)))


def _inertia_of(compiled, index: int, name: str):
    records = compiled.mode_inertia
    if records is None or not 0 <= index < len(records):
        raise ValueError(f"scene mode {name!r} states no modal inertia")
    return records[index]


def _mass_of(compiled, index: int, name: str) -> float:
    record = _inertia_of(compiled, index, name)
    if (record.coordinate, record.unit) != ("length", "kg"):
        raise ValueError(
            f"scene mode {name!r} requires length/kg modal inertia"
        )
    return record.value


def split_label(name: str) -> tuple[str, str]:
    """The element id and coordinate label of a compiled mode name."""
    element, separator, label = name.partition(":")
    if separator:
        return element, label
    return "", name


def _record(compiled, index: int, name: str, hz: float) -> SceneMode:
    faces = compiled.mode_faces
    pairs = compiled.bank.plate_wavenumbers
    element_id, label = split_label(name)
    face = faces[index] if index < len(faces) else None
    pair = None if pairs is None else tuple(float(v) for v in pairs[index])
    return SceneMode(
        element_id, label, float(hz), face, _mass_of(compiled, index, name),
        pair,
    )


def scene_records(state):
    """The scene's modes in the coordinates a body row needs."""
    compiled = scene_assembly(state)
    return tuple(
        _record(compiled, index, name, hz)
        for index, (name, hz) in enumerate(
            zip(compiled.bank.labels, compiled.bank.frequency_hz)
        )
    )


def default_strike_point(geom) -> tuple[float, float, float]:
    """Where a body with no stated strike point is hit."""
    from ..graph import body_scene

    return body_scene.default_strike_point(geom)


def transit_band(geom) -> bool:
    """True when the body's form carries a transverse transit band."""
    from ..graph import body_scene

    return body_scene.has_transit_band(geom)


def encloses_air(compiled) -> bool:
    """True when the scene's elements bound a sealed air volume.

    A panel states the medium behind it, so the scene already says whether
    the body holds air. Nothing downstream needs to recognise the body by
    name to learn it.
    """
    from ..sided_kernel import CAVITY

    return any(element.environment == CAVITY
               for element in compiled.spec.elements)


def plate_contact(compiled) -> bool:
    """True when a plate's point port carries every contact of this body.

    A plate states each point port as a mass-normalized mode amplitude, so
    the compiled bank is the body's own receptance at those points: a force
    there drives each mode by exactly the drive the bank carries, and the sum
    over modes is the surface's compliance. A contact the scene does not
    resolve that way keeps its own local model.
    """
    from ..graph.spec import port_index, split_port_ref

    refs = compiled.spec.contact_ports
    if not refs:
        return False
    kinds = {element.id: element.kind for element in compiled.spec.elements}
    ports = port_index(compiled.spec)
    return all(
        ports.get(ref) == "point"
        and kinds.get(split_port_ref(ref)[0]) == "plate"
        for ref in refs
    )


def plate_orders(compiled):
    """The Kirchhoff orders a compiled plate states through its wavenumbers.

    The scene states the surface a bending coordinate moves as a pair of
    wavenumbers, so the plate family reads its orders back from them instead
    of enumerating the same table a second time.
    """
    dims = compiled.spec.elements[0].dims_m
    frequencies = compiled.bank.frequency_hz
    pairs = compiled.bank.plate_wavenumbers
    if pairs is None:
        if frequencies.size:
            raise ValueError("A compiled plate must state its wavenumbers")
        return ()
    return [(round(float(kx) * dims[0] / PI),
             round(float(ky) * dims[1] / PI), float(hz))
            for (kx, ky), hz in zip(pairs, frequencies)
            if kx > 0.0 and ky > 0.0]

