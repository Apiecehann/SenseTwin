"""Elements, junctions and compilers for acoustic assemblies."""
from __future__ import annotations

from .assemble import AssemblyDiagnostics, CompiledAssembly
from .cache import clear_cache, compile_assembly
from .compiler import CompiledPhysical, compile_physical
from .physical import Anchor, Fixed, Mount, PhysicalGraph, PrescribedMotion
from .contact_profile import ContactProfile
from .inertia import ModalInertia, mass_inertia, volume_inertia
from .layer_profile import LayerProfile
from .model import ComponentModel
from .plate_profile import PlateProfile
from .presets import double_panel, guitar_body, sealed_box_lid
from .scene_bowl import bowl_scene
from .scene_box import box_scene
from .scene_frame import frame3d_element, frame_element
from .scene_layer import backed_rubber_scene
from .scene_porous import loaded_porous_scene, porous_pad_scene
from .scene_rail import baseplate_scene, rail_bench_scene, rail_scene
from .scene_rod import solid_cylinder_scene, wire_rack_scene
from .scene_solid import solid_block_scene, solid_sphere_scene
from .scene_table import table_scene
from .scene_tread import stair_tread_scene
from .scene_vessel import vessel_scene
from .scene_wall import wall_scene
from .scenes import flat_plate_scene, flat_table_scene
from .spec import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    JunctionSpec,
    PortSpec,
)

__all__ = [
    "Anchor",
    "AssemblyDiagnostics",
    "AssemblySpec",
    "AssemblySpecError",
    "CompiledAssembly",
    "CompiledPhysical",
    "ComponentModel",
    "ContactProfile",
    "ElementSpec",
    "JunctionSpec",
    "LayerProfile",
    "ModalInertia",
    "PlateProfile",
    "Fixed",
    "Mount",
    "PhysicalGraph",
    "PrescribedMotion",
    "PortSpec",
    "backed_rubber_scene",
    "baseplate_scene",
    "bowl_scene",
    "box_scene",
    "clear_cache",
    "compile_assembly",
    "compile_physical",
    "double_panel",
    "frame3d_element",
    "frame_element",
    "flat_plate_scene",
    "flat_table_scene",
    "guitar_body",
    "loaded_porous_scene",
    "mass_inertia",
    "porous_pad_scene",
    "rail_bench_scene",
    "rail_scene",
    "sealed_box_lid",
    "solid_block_scene",
    "solid_cylinder_scene",
    "solid_sphere_scene",
    "stair_tread_scene",
    "table_scene",
    "vessel_scene",
    "volume_inertia",
    "wall_scene",
    "wire_rack_scene",
]
