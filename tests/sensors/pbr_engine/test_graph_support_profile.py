"""A support junction can take its stiffness from a contact profile."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    ContactProfile,
    JunctionSpec,
    compile_assembly,
    flat_plate_scene,
)


def _footed(profile=None, stiffness=None):
    """One plate on a single foot, stated either way."""
    base = flat_plate_scene(points=((0.1, 0.05, 0.0),))
    junction = JunctionSpec(
        "foot", "support", ("plate.p0",),
        stiffness_n_m=stiffness, contact_profile=profile,
    )
    return replace(base, junctions=(junction,))


def test_a_support_profile_derives_its_stiffness_from_its_load():
    profile = ContactProfile(load_n=10.0, radius_m=0.01,
                             effective_modulus_pa=1.0e9)
    hertz = 4.0 / 3.0 * 1.0e9 * math.sqrt(profile.radius_m)
    stiffness = 1.5 * hertz * (profile.load_n / hertz) ** (1.0 / 3.0)
    derived = compile_assembly(_footed(profile=profile)).bank
    explicit = compile_assembly(_footed(stiffness=stiffness)).bank
    np.testing.assert_allclose(
        derived.frequency_hz, explicit.frequency_hz, rtol=1.0e-12
    )


def test_a_support_profile_stiffens_with_the_load():
    low = compile_assembly(_footed(
        profile=ContactProfile(load_n=1.0, radius_m=0.01))).bank
    high = compile_assembly(_footed(
        profile=ContactProfile(load_n=100.0, radius_m=0.01))).bank
    assert high.frequency_hz[0] > low.frequency_hz[0]
