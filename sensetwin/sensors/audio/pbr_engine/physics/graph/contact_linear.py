"""The stiffness and damping a contact or a support junction adds.

A Hertz contact's tangent stiffness follows from the load it carries, so a
profile states the load and the radius and this module derives the pair. A
two-ended contact and a one-ended support share the derivation: the support's
far end is rigid, so its series modulus comes from its own element and its
damping mass is that element's own mass.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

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
    stiffness = _profile_stiffness(junction, context, profile)
    damping = _profile_damping(junction, context, profile, stiffness)
    return stiffness, damping


def support_values(junction: JunctionSpec,
                   context: JunctionContext) -> tuple[float, float]:
    """The stiffness and damping of a support against a rigid far end."""
    profile = junction.contact_profile
    if profile is None:
        return junction.stiffness_n_m or 0.0, junction.damping_ns_m or 0.0
    stiffness = _profile_stiffness(junction, context, profile)
    if junction.damping_ns_m is not None:
        return stiffness, junction.damping_ns_m
    mass = _element_mass(context, junction.ports[0])
    return stiffness, 2.0 * profile.damping_ratio * np.sqrt(stiffness * mass)


def _series_modulus(context: JunctionContext,
                    junction: JunctionSpec) -> float:
    inverse = 0.0
    for ref in junction.ports:
        element_id, _ = split_port_ref(ref)
        material = context.components[element_id].material
        if material is None:
            raise ValueError(
                f"junction {junction.id!r}: contact needs a solid element"
            )
        inverse += (1.0 - material.poisson ** 2) / material.contact_modulus_pa
    return 1.0 / inverse


def _contact_stiffness(profile: ContactProfile,
                       context: JunctionContext,
                       junction: JunctionSpec) -> float:
    modulus = (profile.effective_modulus_pa
               or _series_modulus(context, junction))
    hertz = 4.0 / 3.0 * modulus * np.sqrt(profile.radius_m)
    indentation = (profile.load_n / hertz) ** (2.0 / 3.0)
    return 1.5 * hertz * np.sqrt(indentation)


def _contact_mass(context: JunctionContext,
                  junction: JunctionSpec) -> float:
    masses = [
        context.components[split_port_ref(ref)[0]].total_mass_kg
        for ref in junction.ports
    ]
    return masses[0] * masses[1] / (masses[0] + masses[1])


def _element_mass(context: JunctionContext, ref: str) -> float:
    element_id, _ = split_port_ref(ref)
    return context.components[element_id].total_mass_kg


def _profile_stiffness(junction: JunctionSpec, context: JunctionContext,
                       profile: ContactProfile) -> float:
    if junction.stiffness_n_m is not None:
        return junction.stiffness_n_m
    return _contact_stiffness(profile, context, junction)


def _profile_damping(junction: JunctionSpec, context: JunctionContext,
                     profile: ContactProfile, stiffness: float) -> float:
    if junction.damping_ns_m is not None:
        return junction.damping_ns_m
    return (2.0 * profile.damping_ratio
            * np.sqrt(stiffness * _contact_mass(context, junction)))
