"""Body shape and support-boundary vocabulary shared by evidence and physics."""
from __future__ import annotations

SHAPES = {"solid_block", "solid_sphere", "closed_hollow_box", "open_cyl_vessel",
          "thin_bowl_shell", "porous_mat", "flat_table", "flat_plate",
          "isotropic_plate", "orthotropic_plate", "solid_cylinder",
          "fixed_wall", "wire_rack", "stair_tread"}
SHELLS = {"open_cyl_vessel", "thin_bowl_shell"}
SUPPORT_BOUNDARIES = frozenset({
    "free", "table_resting", "edge_clamped", "nested_in_vessel",
    "rail_supported", "fixed_static", "wire_rack",
})
