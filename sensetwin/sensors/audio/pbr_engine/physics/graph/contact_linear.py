"""The stiffness and damping a contact or a support junction adds.

A Hertz contact's tangent stiffness follows from the load it carries, so a
profile states the load and the radius and this module derives the pair. A
two-ended contact and a one-ended support share the derivation: the support's
far end is rigid, so its series modulus comes from its own element and its
damping mass is that element's own mass.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .numeric import run

from .contact_profile import ContactProfile
from .spec import JunctionSpec, split_port_ref

if TYPE_CHECKING:
    from .junctions import JunctionContext


def contact_values(junction: JunctionSpec,
                   context: JunctionContext) -> tuple[float, float]:
    """The stiffness and damping of a two-ended contact junction."""
    profile = junction.contact_profile
    if profile is None:
        if junction.stiffness_n_m is None:
            raise ValueError(
                f"junction {junction.id!r}: contact needs a stiffness"
            )
        return junction.stiffness_n_m, junction.damping_ns_m or 0.0
    return _values(junction, context, profile)


def support_values(junction: JunctionSpec,
                   context: JunctionContext) -> tuple[float, float]:
    """The stiffness and damping of a support against a rigid far end."""
    profile = junction.contact_profile
    if profile is None:
        return junction.stiffness_n_m or 0.0, junction.damping_ns_m or 0.0
    return _values(junction, context, profile)


def _material_data(parts, junction):
    values = []
    for part in parts:
        material = part.material
        if material is None:
            raise ValueError(
                f"junction {junction.id!r}: contact needs a solid element"
            )
        values.extend([material.poisson, material.contact_modulus_pa])
    return values


def _coefficients(junction, context, profile, stiffness, damping):
    refs = junction.ports if junction else ()
    parts = [context.components[split_port_ref(ref)[0]]
             for ref in refs]
    modulus = profile.effective_modulus_pa
    materials = []
    if stiffness is None and modulus is None:
        materials = _material_data(parts, junction)
    masses = [part.total_mass_kg for part in parts]
    params = [stiffness is not None, stiffness or 0,
              damping is not None, damping or 0, modulus or 0,
              profile.radius_m, profile.load_n, profile.damping_ratio,
              *(masses + [0, 0])[:2]]
    return tuple(run(508, params, 2, materials))


def _values(junction, context, profile):
    return _coefficients(junction, context, profile, junction.stiffness_n_m,
                         junction.damping_ns_m)


def _contact_stiffness(profile: ContactProfile,
                       context: JunctionContext,
                       junction: JunctionSpec) -> float:
    return _coefficients(junction, context, profile, None, 0)[0]
