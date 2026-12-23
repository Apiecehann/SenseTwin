"""A04 structural reduction in metres, kilograms and seconds."""

from math import cos, pi, prod, sin

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec, ElementSpec, JunctionSpec, PhysicalGraph, PortSpec,
    compile_physical,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.physical import (
    Anchor, DynamicContact, Fixed, Mount,
)

from .audio_solver import BLADE, PATTY, PLATE

# Developed dimensions of aud04_assets._spatula. Neck bends at both ends.
HANDLE = (.088, .022, .014)
TANG = (.056, .016, .0034)
NECK = (.046, .036, .003)
HEEL = (.012, .064, .00046)
TINE = (.034, .016, .00046)


def _point(name, x, y, z, sign=1, cell=None):
    return PortSpec(name, "point", (x, y, z), normal=(0, 0, sign),
                    cell_m=cell)


def _grid(dims):
    a, b, h = dims
    for i, x in enumerate((-.48, 0., .48)):
        for j, y in enumerate((-.46, 0., .46)):
            yield _point(f"face{i}{j}", a*x, b*y, -h/2, -1,
                         (a / 3, b / 3))


def _joint_cell(port, dims):
    from dataclasses import replace

    edge = min(dims[:2])
    return replace(port, cell_m=port.cell_m or (edge, edge))


def _piece(name, dims, material, mass, ports):
    # Peak-normalized rectangular modes have mean square 1/4.
    return ElementSpec(
        name, "plate", material, dims, boundary="free",
        modal_mass_kg=mass / 4, thickness_m=dims[2],
        ports=tuple(_joint_cell(p, dims) for p in ports),
        rigid_body=True, vector_traction=True,
    )


def _nominal(dims, material):
    return prod(dims) * resolve_si_material(material).density_kg_m3


def _spatula():
    wood, steel = PATTY.material, BLADE.material
    parts = (TANG, NECK, HEEL, TINE, TINE)
    nominal = _nominal(HANDLE, wood)
    nominal += sum(_nominal(d, steel) for d in parts)
    scale = BLADE.mass_kg / nominal

    def piece(name, dims, extra=(), material=steel):
        half = .46 * dims[0]
        ends = (_point("root", -half, 0, 0), _point("end", half, 0, 0))
        mass = scale * _nominal(dims, material)
        ports = ends + extra + tuple(_grid(dims))
        return _piece(name, dims, material, mass, ports)

    yield piece("handle", HANDLE, (_point("grip", 0, 0, 0),), wood)
    yield piece("tang", TANG)
    yield piece("neck", NECK)
    forks = (_point("left", .0055, .024, 0),
             _point("right", .0055, -.024, 0))
    yield piece("heel", HEEL, forks)
    for side in ("left", "right"):
        yield piece(side, TINE)


def _disk_grid(radius, height, sign):
    cell = (radius / 3,) * 2
    yield _point("face0", 0, 0, sign * height / 2, sign, cell)
    for ring in range(1, 4):
        r = ring * radius / 3
        for j in range(8):
            a = j * pi / 4
            yield _point(f"face{ring}_{j}", r*cos(a), r*sin(a),
                         sign * height / 2, sign, cell)


def _disk(name, material, radius, depth, sign, mounts=(), mass=None):
    face = tuple(_disk_grid(radius, depth, sign))
    return ElementSpec(
        name, "plate", material, (radius, radius, depth),
        boundary="free", planform="circular", thickness_m=depth,
        modal_mass_kg=mass, ports=face + mounts,
        rigid_body=True, vector_traction=True,
    )


def _dish(name, radius):
    from .tac_01_fragile_chip import PLATE_FLOOR_Z

    h = PLATE_FLOOR_Z
    # Four samples with the uniform footprint's mean square radius.
    pads = tuple(_point(f"pad{i}", x*radius/2, y*radius/2, -h/2, -1,
                        (radius,) * 2)
                 for i, (x, y) in enumerate(
                     ((1, 1), (1, -1), (-1, 1), (-1, -1))))
    return _disk(name, PLATE.material, .1025, h, 1, pads)


def _bond(a, b):
    return JunctionSpec("bond_" + b, "spring", (a, b + ".root"),
                        stiffness_n_m=2e7, damping_ns_m=4.)


def _mount(name, ref, k, c):
    edge = JunctionSpec(name, "spring", (ref, "Fixed." + name),
                        stiffness_n_m=k, damping_ns_m=c)
    return Mount(edge)


def _supports():
    yield _mount("fingers", "handle.grip", 4e4, 8.)
    for i in range(4):
        yield _mount(f"pad{i}", f"source.pad{i}", 2e5, 12.)
        yield _mount(f"table{i}", f"target.pad{i}", 2e6, 4.)


def graph():
    disc = _disk("disc", PATTY.material, .022, .0082, -1,
                 mass=PATTY.mass_kg)
    pieces = (*_spatula(), disc, _dish("source", .083),
              _dish("target", .086))
    joints = (_bond("handle.end", "tang"), _bond("tang.end", "neck"),
              _bond("neck.end", "heel"), _bond("heel.left", "left"),
              _bond("heel.right", "right"))
    refs = tuple(f"{e.id}.{p.id}" for e in pieces for p in e.ports
                 if p.id.startswith("face"))
    structure = AssemblySpec(pieces, joints, refs, name="A04")
    mounts = tuple(_supports())
    ports = {f"{e.id}.{p.id}": p for e in pieces for p in e.ports}
    anchors = tuple(Anchor(m.edge.id, ports[m.edge.ports[0]].position)
                    for m in mounts)
    contacts = (
        DynamicContact("blade_plate", "heel.face11", "source.face0"),
        DynamicContact("patty_target", "disc.face0", "target.face0"),
    )
    return PhysicalGraph(structure, Fixed(anchors), mounts, contacts)


def compile_scene():
    return compile_physical(graph())
