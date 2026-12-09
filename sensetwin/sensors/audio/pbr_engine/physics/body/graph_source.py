"""The scene a body compiles from, once its family has migrated.

A migrated family takes its mode set from the scene template and keeps its
own drive, loss and pickup calibration in ``body_modes``. This module is the
one place that turns a body's state into the scene layer's context and asks
the ordered rule table whether the family has moved, so no body stage has to
read a shape name or know which template builds it.
"""
from __future__ import annotations

from ...core.constants import PI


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
        structural_damping_scale=state.structural_damping_scale,
    )


def scene_assembly(state):
    """The compiled scene behind a migrated body, or None before migration.

    ``None`` means the legacy body stages own this family: the rule table
    still matched, but the family has not moved yet, so the caller keeps its
    own mode enumeration.
    """
    from ..graph import body_scene, compile_assembly

    context = _context(state)
    if body_scene.match_rule(context).name not in body_scene.MIGRATED:
        return None
    return compile_assembly(body_scene.body_spec(context))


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
