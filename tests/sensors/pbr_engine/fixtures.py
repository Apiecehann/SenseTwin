"""Shared physical canary fixtures for the acoustic regression suite."""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np

from reference_kernel import ReferenceSymbol
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.presets import PBRAcousticLibrary
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    SI_MATERIALS,
    resolve_si_material as material,
)

ROOT = Path(__file__).resolve().parents[3]
ENGINE_DIR = ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine"
MECHANISMS = {
    "cup": ("open_vessel_chime", "aluminum", "steel"),
    "box": ("hollow_box_lid_tap", "thin_wood_shell", "vulcanized_rubber"),
    "wood": ("solid_block_slide_impact", "hardwood", "hardwood"),
    "nest": ("hollow_vessel_nesting", "stainless_steel", "stainless_steel"),
    "mat": ("elastic_bounce", "elastic_rubber", "woven_textile_mat"),
    "roll": ("solid_sphere_roll_collide", "phenolic_sphere", "hardwood"),
    "guide": ("planar_guided_slide", "hardwood", "wood_medium"),
}


def observation(body, points=None, **kwargs):
    kind, first, second = MECHANISMS[body]
    if points is None:
        points = [(0.0, 0.0, 0.0)]
    velocity = kwargs.pop("velocity", 1.0)
    work = kwargs.pop("energy", 0.014)
    events = [
        DiscreteStrikeEvent(
            0.005 + idx * 0.12,
            work,
            velocity,
            0.0003,
            math.hypot(x, y),
            z,
            x,
            y,
        )
        for idx, (x, y, z) in enumerate(points)
    ]
    defaults = dict(
        mass_kg=0.14 if body == "cup" else 0.10,
        vessel_height_m=0.155,
        contact_kd=320.0 if body == "cup" else None,
        support_length_m=1.0,
        slide_surface_material="hardwood",
    )
    defaults.update(kwargs)
    return CausalSceneObservation(
        kind,
        0.45,
        int(0.45 * SR),
        1234,
        primary_material=first,
        secondary_material=second,
        events=events,
        **defaults,
    )


def compile_obs(obs):
    a, b, table = PBRPhysicalRenderer._contact_geometry(obs)
    events = [
        ImpactEvent(
            e.time_s,
            e.v_impact_m_s,
            (e.rel_dx_m, e.rel_dy_m, e.rel_dz_m),
            e.energy_j,
        )
        for e in obs.events
    ]
    return compile_two_body_impact_plan(
        material(a.material),
        material(b.material),
        a,
        b,
        events,
        table,
        obs.contact_kd,
    )


def canary_observations(*, observation_factory=observation):
    """Local canaries reconstructed from the supervisor's physical inputs."""
    cup = observation_factory(
        "cup",
        [(0.036, 0.0, 0.145), (0.0, 0.0, 0.0)],
        energy=0.003525,
        velocity=0.0454,
        target_mass_kg=0.21,
    )
    cup = replace(
        cup,
        duration_s=8.0,
        n_samples=8 * SR,
        events=[
            replace(e, time_s=s) for e, s in zip(cup.events, (1.204, 4.821))
        ],
    )
    def box(dx):
        return observation_factory(
            "box", [(dx, 0.0, 0.0)], energy=0.003366, velocity=0.045,
            mass_kg=0.07,
        )

    mass = 0.17
    span = (mass / material("hardwood").density_kg_m3) ** (1 / 3)
    dims = (2 * span, span, span / 2)

    def stack(work, speed):
        return observation_factory(
            "wood",
            mass_kg=mass,
            target_mass_kg=mass,
            specimen_dims_m=dims,
            support_dims_m=dims,
            energy=work,
            velocity=speed,
        )

    speed_b = math.sqrt(2 * 0.042 / (mass / 2))
    speed_a = speed_b * (0.315 / 0.391) ** 5
    wood = observation_factory(
        "wood",
        mass_kg=0.095,
        target_mass_kg=0.065,
        char_length_m=(0.095 / 650) ** (1 / 3),
        target_char_length_m=(0.065 / 650) ** (1 / 3),
        energy=0.001389,
        velocity=0.20,
        contact_kd=120.0,
    )
    wood = replace(wood, duration_s=1.5, n_samples=int(1.5 * SR))
    times = np.arange(wood.n_samples) / SR
    sliding = np.interp(
        times, [0.80, 0.90, 1.0, 1.15, 1.35], [0.0, 1.0, 1.0, 0.14, 0.0]
    )
    miss = replace(
        wood, events=[], power_w_48k=0.07 * sliding,
        slip_speed_48k=0.18 * sliding,
    )
    hit = replace(miss, events=[replace(wood.events[0], time_s=1.096)])
    return {
        "cup": cup,
        "box_center": box(0.0),
        "box_edge": box(0.42 * 0.18),
        "wood_light": stack(0.5 * (mass / 2) * speed_a ** 2, speed_a),
        "wood_strong": stack(0.097, speed_b),
        "nest": observation_factory(
            "nest",
            mass_kg=0.18,
            target_mass_kg=0.432,
            support_dims_m=(0.22, 0.22, 0.049),
            slide_surface_material="stainless_steel",
            energy=0.014,
            velocity=0.30,
        ),
        "slide_hit": hit,
        "slide_miss": miss,
        "mat": observation_factory(
            "mat", support_dims_m=(0.35, 0.28, 0.0125)),
    }


def rail_observation():
    """The rail family's canary: a punch on the slab of the guide fixture.

    The slab stands on two interior lines, those lines are cut into the
    measured steel baseplate, and the baseplate stands on the bench. The
    observation carries the fixture's own measured footprint, gauge and
    placement, so the three objects are the family's own and not a canvas.
    """
    base = observation("guide")
    return replace(
        base,
        primary_material="aluminum",
        secondary_material="hardwood",
        mass_kg=0.318086,
        target_mass_kg=0.44928,
        events=[
            replace(event, time_s=0.02, energy_j=0.0029426,
                    v_impact_m_s=0.04001)
            for event in base.events
        ],
        primary_shape="solid_cylinder",
        secondary_shape="flat_plate",
        primary_dims_m=(0.025, 0.06, 0.025),
        secondary_dims_m=(0.24, 0.16, 0.018),
        support_boundary_b="rail_supported",
        support_table_material="hardwood",
        table_dims_m=(1.2, 0.8, 0.05),
        primary_geometry_basis="physical_spec",
        secondary_geometry_basis="physical_spec",
        support_flexural_modulus_pa=1.2e9,
        rail_spacing_m=0.17,
        rail_radius_m=0.008,
        fixture_mass_kg=4.87,
        fixture_footprint_m=(0.3, 0.23),
        fixture_thickness_m=0.008,
        fixture_offset_m=(0.0, 0.1),
        reduced_contact_radius_m=0.018,
    )


def tape_observation():
    return replace(
        observation("wood", []),
        mechanism_kind="joint_lugre_and_seal",
        joint_submode="tape_measure",
        primary_material="steel",
        secondary_material="hardwood",
        n_samples=4800,
        duration_s=0.1,
        load_n_48k=np.ones(4800),
        slip_speed_48k=np.linspace(0.02, 0.12, 4800),
    )


def golden_observations():
    observations = dict(canary_observations())
    observations["tape"] = tape_observation()
    # The rail canary joined the set with the baseline that first stored it.
    # Before that its render was pinned by its own movement entry, because
    # golden_v4 held no buffer for a family that had not migrated.
    observations["guide"] = rail_observation()
    return observations


def fixture_library():
    """A library with the synthetic scrape strips the canaries expect.

    The measured Clatter strips live outside this repository, so the canaries
    inject deterministic replacements instead of reading them from disk.
    """
    lib = PBRAcousticLibrary()
    lib._strip_cache = {
        m.scrape_strip: (np.sin(np.arange(1024) * 0.7), 0.00001394068, 1.0)
        for m in SI_MATERIALS.values()
        if m.scrape_strip
    }
    lib._strip_grain_cache = {
        m.scrape_strip: (np.sin(np.arange(128) * 0.7), 0.0035)
        for m in SI_MATERIALS.values()
        if m.scrape_strip
    }
    return lib


def make_renderer():
    obj = PBRPhysicalRenderer.__new__(PBRPhysicalRenderer)
    obj.sdt_so = ReferenceSymbol()
    obj.native_batch = NativeBatch(obj.sdt_so)
    obj.lib = fixture_library()
    return obj
