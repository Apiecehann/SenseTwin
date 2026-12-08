"""Constrained node-graph acoustic assemblies: elements, junctions, compiler."""
from __future__ import annotations

from .assemble import AssemblyDiagnostics, CompiledAssembly
from .cache import clear_cache, compile_assembly
from .model import ComponentModel
from .plate_profile import PlateProfile
from .presets import double_panel, guitar_body, sealed_box_lid
from .scenes import flat_plate_scene
from .spec import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    JunctionSpec,
    PortSpec,
)

__all__ = [
    "AssemblyDiagnostics",
    "AssemblySpec",
    "AssemblySpecError",
    "CompiledAssembly",
    "ComponentModel",
    "ElementSpec",
    "JunctionSpec",
    "PlateProfile",
    "PortSpec",
    "clear_cache",
    "compile_assembly",
    "double_panel",
    "flat_plate_scene",
    "guitar_body",
    "sealed_box_lid",
]
