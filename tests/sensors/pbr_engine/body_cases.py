"""Canonical body descriptions shared by the scene and migration tests."""
from __future__ import annotations

from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)

LOAD = BodyGeometrySpec(
    "hardwood", "solid_block", 0.10, (0.05, 0.04, 0.03), 0.03, "free",
)


def make_body(shape, material, dims, wall=0.0, boundary="free", mass=0.12,
              **extra):
    return BodyGeometrySpec(
        material, shape, mass, dims, wall, boundary, **extra,
    )


CASES = {
    "solid_block": make_body("solid_block", "hardwood", (0.05, 0.04, 0.03),
                             wall=0.03),
    "solid_sphere": make_body("solid_sphere", "hardwood",
                              (0.08, 0.08, 0.08), wall=0.08),
    "closed_hollow_box": make_body(
        "closed_hollow_box", "hardwood", (0.12, 0.10, 0.06), wall=0.006),
    "open_cyl_vessel": make_body(
        "open_cyl_vessel", "aluminum", (0.036, 0.12, 0.0005), wall=0.001,
        boundary="table_resting"),
    "thin_bowl_shell": make_body(
        "thin_bowl_shell", "porcelain", (0.06, 0.03, 0.004), wall=0.004),
    "porous_mat": make_body(
        "porous_mat", "open_cell_foam", (0.20, 0.20, 0.012), wall=0.012,
        boundary="table_resting"),
    "flat_table": make_body("flat_table", "hardwood", (0.30, 0.20, 0.02),
                            wall=0.02, boundary="table_resting"),
    "flat_plate": make_body("flat_plate", "hardwood", (0.20, 0.15, 0.004),
                            wall=0.004),
    "isotropic_plate": make_body("isotropic_plate", "hardwood",
                                 (0.20, 0.15, 0.004), wall=0.004),
    "orthotropic_plate": make_body("orthotropic_plate", "hardwood",
                                   (0.20, 0.15, 0.004), wall=0.004),
    "stair_tread": make_body("stair_tread", "mineral_stone",
                             (0.30, 0.25, 0.03), wall=0.03,
                             boundary="fixed_static"),
    "wire_rack": make_body("wire_rack", "steel", (0.30, 0.004, 0.004),
                           wall=0.004, boundary="wire_rack"),
    "solid_cylinder": make_body("solid_cylinder", "steel",
                                (0.004, 0.30, 0.004), wall=0.004),
    "fixed_wall": make_body("fixed_wall", "hardwood", (0.60, 0.40, 0.02),
                            wall=0.02, boundary="fixed_static",
                            mass=3.456),
}

BACKED = make_body(
    "flat_plate", "silicone", (0.10, 0.10, 0.005), wall=0.005,
    boundary="table_resting",
)

RAIL = make_body(
    "flat_plate", "hardwood", (0.24, 0.16, 0.018), wall=0.018,
    boundary="rail_supported", rail_spacing_m=0.17, rail_radius_m=0.008,
)

