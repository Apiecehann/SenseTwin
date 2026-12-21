"""Equivalent Bench geometry and material priors for rigid PBR."""

import math
import re

from sensetwin.content.contact_materials import GLAZED_CERAMIC
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame,
    MicrophonePose,
    MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)

MIC = (0.9203662924871667, 0.38560764287436067, 0.1840949784484737)
CENTER = (0.5, 0.1, 0.08)


def _material(name):
    try:
        return resolve_si_material(name)
    except KeyError:
        family = re.sub(r"_\d+$", "", name)
        aliases = dict(
            wood_hard="hardwood", wood_solid="wood_medium",
            plastic_hard="acrylic",
        )
        return resolve_si_material(aliases.get(family, family))


def _body(center, dims, shape, mass, material):
    return dict(center_m=center, dims_m=dims, shape=shape, mass_kg=mass,
                material=material, basis="config")


def _specimen(meta, center, mug):
    stock = _material(meta.material)
    if mug:
        # daily_product_assets white mug radius, height and wall gauge.
        dims = (0.036, 0.084, 0.0031)
        return _body(center, dims, "open_cyl_vessel", meta.mass_kg, stock.name)
    side = (meta.mass_kg / stock.density_kg_m3) ** (1 / 3)
    return _body(center, (side,) * 3, "solid_block", meta.mass_kg, stock.name)


def _support(center, pair, solved):
    if solved:
        return _body(center, (.175, .175, .005), "flat_table",
                     .115, "ceramic")
    if pair == "mug_rack":
        # Acoustic proxy for the post, using the product's authored inertia.
        dims = (0.377, 0.021, 0.021)
        return _body(center, dims, "solid_block", 0.12, "hardwood")
    dims = (0.30, 0.24, 0.02)
    stock = resolve_si_material("wood_medium")
    mass = math.prod(dims) * stock.density_kg_m3
    return _body(center, dims, "flat_table", mass, stock.name)


def _scene(meta, duration, seed, pair="", center=CENTER, *, solved=False):
    mug = pair in ("mug_table", "mug_rack")
    body = _specimen(meta, center, mug)
    surface = _support(center, pair, solved)
    surface["kinematic"] = True
    dims = body["dims_m"]
    support = surface["dims_m"]
    radius = dims[0] if mug else dims[0] / 2
    return CausalSceneObservation(
        "solid_block_slide_impact", duration, round(duration * SR), seed,
        primary_material=body["material"],
        secondary_material=surface["material"],
        mass_kg=meta.mass_kg, target_mass_kg=surface["mass_kg"],
        reduced_contact_radius_m=getattr(meta, "radius_m", None),
        char_length_m=max(dims), rolling_radius_m=radius,
        support_length_m=max(support), specimen_dims_m=dims,
        support_dims_m=support, primary_geometry_basis="config",
        secondary_geometry_basis="config", primary_shape=body["shape"],
        secondary_shape=surface["shape"], secondary_is_static=True,
        primary_dims_m=dims, secondary_dims_m=support,
        support_boundary_b="fixed_static",
        scene_bodies=dict(specimen=body, support=surface),
        contact_mu=GLAZED_CERAMIC.sliding if mug else 0.45,
        contact_kd=320.0,
        microphone_frames=tuple(
            MicrophoneFrame(t, (MicrophonePose(MIC),))
            for t in (0.0, duration)
        ),
        microphones=(MicrophoneSpec("bench", MicrophonePose(MIC)),),
    )
