"""Build the measured rigid graph from validated scene dimensions."""

from dataclasses import replace
import math

import numpy as np

from sensetwin.content.audio_geometry.collide import BLOCKS, block_geometry
from .rigid_cuboids import blocks
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.scene_solid import (
    solid_block_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.scene_table import (
    table_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import PortSpec


_TABLE_SPACING_M = 0.05


def _axis(limit, spacing):
    count = math.ceil(limit / spacing)
    return tuple(i * spacing for i in range(-count, count + 1)
                 if abs(i * spacing) <= limit + 1e-12)


def _face_center_ports(prefix, dims, offset):
    ports = []
    for axis in range(3):
        for sign, suffix in ((-1.0, "minus"), (1.0, "plus")):
            position = list(offset)
            normal = [0.0, 0.0, 0.0]
            direction = [0.0, 0.0, 0.0]
            position[axis] += sign * dims[axis] / 2.0
            normal[axis] = sign
            direction[(axis + 1) % 3] = 1.0
            ports.append(PortSpec(
                f"{prefix}_{suffix}{axis}", "point",
                position=tuple(position), normal=tuple(normal),
                direction=tuple(direction), radius_m=0.001))
    return tuple(ports)


def _traction_element(element, ports, mass):
    return replace(element, ports=ports, rigid_body=True,
                   vector_traction=True, rigid_mass_kg=mass)


def _block_spec(name, dims, mass=None, offset=(0., 0., 0.), stock=None):
    mass = block_geometry(name)[1][0] if mass is None else mass
    base = solid_block_scene(stock or "steel", dims,
                             local_mass_kg=mass)
    ports = _face_center_ports("face", dims, offset)
    element = _traction_element(base.elements[0], ports, mass)
    refs = tuple(f"block.{port.id}" for port in ports)
    return replace(base, elements=(element,), junctions=(),
                   contact_ports=refs, support_ports=refs)


def _table_spec(dims):
    base = table_scene("hardwood", dims)
    density = resolve_si_material("hardwood").density_kg_m3
    mass = float(np.prod(dims)) * density
    ports = []
    inset = _TABLE_SPACING_M / 2.0
    xs = _axis(dims[0] / 2.0 - inset, _TABLE_SPACING_M)
    ys = _axis(dims[1] / 2.0 - inset, _TABLE_SPACING_M)
    grid = tuple((x, y) for x in xs for y in ys)
    for index, (x, y) in enumerate(grid):
        ports.append(PortSpec(
            f"sliding_{index}", "point",
            position=(x, y, dims[2] / 2.0),
            normal=(0.0, 0.0, 1.0)))
    element = _traction_element(base.elements[0], ports, mass)
    refs = tuple(f"plate.{port.id}" for port in ports)
    return replace(base, elements=(element,), junctions=(),
                   contact_ports=refs, support_ports=refs)


def group_specs(cfg, robot_geometry):
    """Build table and block graphs from the scene's physical geometry."""
    table_dims = tuple(float(value) for value in cfg.scene.table.spawn.size)
    specs = {"table": _table_spec(table_dims)}
    pair = blocks(cfg)
    if pair:
        specs.update({k: _block_spec(k, v.size, v.mass, stock=v.material)
                      for k, v in pair.items()})
    else:
        specs["specimen"] = _block_spec(
            "specimen", BLOCKS["specimen"]["size"])
        specs["support"] = _block_spec(
            "support", BLOCKS["support"]["size"], stock="hardwood")
    specs.update({name: _block_spec(
        name, geometry.dimensions_m, geometry.mass_kg, geometry.offset_m)
        for name, geometry in robot_geometry.items()})
    return specs
