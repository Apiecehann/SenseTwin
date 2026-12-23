"""Authored scenes and members shared by the contact-group tests.

The scenes are deliberately small: a plate with one or more point support
ports and a solid block with two, so a chain can use a distinct port at each
end. Every point port states a curvature radius, because a group refuses a
contact whose two faces state none.
"""
from __future__ import annotations

from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    PortSpec,
    JunctionSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    GroupObject,
    ObjectPose,
    components,
    contacts,
)

RADIUS_M = 0.01
MASS_KG = 0.2
_DIMS = (0.4, 0.3, 0.005)


def plate_scene(points=((0.0, 0.0, 0.0),), dims=_DIMS):
    """A free plate whose top face opens one point port per entry."""
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point, radius_m=RADIUS_M)
        for index, point in enumerate(points)
    )
    element = ElementSpec(
        "plate", "plate", "hardwood", dims, boundary="free",
        thickness_m=dims[2], ports=ports,
    )
    refs = tuple(f"plate.{port.id}" for port in ports)
    return AssemblySpec(
        (element,), (), contact_ports=refs, support_ports=refs,
    )


def port_scene(radius_m=RADIUS_M, support=True):
    """One free plate with a single point port, sized or flat at will."""
    port = PortSpec("p0", "point", radius_m=radius_m)
    element = ElementSpec(
        "plate", "plate", "hardwood", _DIMS, boundary="free",
        thickness_m=_DIMS[2], ports=(port,),
    )
    refs = ("plate.p0",) if support else ()
    return AssemblySpec(
        (element,), (), contact_ports=("plate.p0",), support_ports=refs,
    )


def line_scene(stiffness=None, length=0.2):
    """One free plate with a single rail line, at a stated stiffness."""
    port = PortSpec("rail", "line", direction=(0.0, 1.0, 0.0),
                    length_m=length, line_stiffness_n_m2=stiffness)
    element = ElementSpec(
        "plate", "plate", "hardwood", _DIMS, boundary="free",
        thickness_m=_DIMS[2], ports=(port,),
    )
    return AssemblySpec(
        (element,), (), support_ports=("plate.rail",),
    )


def block_scene(dims=(0.1, 0.08, 0.04), material="hardwood"):
    """A solid block with a port at each end, so a chain can bind both."""
    ports = tuple(
        PortSpec(f"p{index}", "point", radius_m=RADIUS_M)
        for index in range(2)
    )
    element = ElementSpec(
        "block", "solid", material, dims, boundary="free",
        ports=ports, max_modes=6,
    )
    refs = tuple(f"block.{port.id}" for port in ports)
    return AssemblySpec(
        (element,), (), contact_ports=refs, support_ports=refs,
    )


def member(object_id, scene=None, mass_kg=MASS_KG,
           position=(0.0, 0.0, 0.0), pose=None):
    return GroupObject(
        object_id, scene or block_scene(), mass_kg=mass_kg,
        pose=pose or ObjectPose(position=position),
    )


def hold(support, ported, time_s=0.0, duration_s=0.5, normal=None):
    return ContactRecord.sustained(
        time_s, duration_s, 1.0, port_a=support, port_b=ported, normal=normal,
    )


def strike(port_a, port_b, time_s=0.01):
    return ContactRecord(
        time_s=time_s, port_a=port_a, port_b=port_b,
        normal=(0.0, 0.0, -1.0),
    )


def preload(hold, force_n=1.0, position=(0.0, 0.0, 0.0)):
    """Measured evidence fixture for one coincident authored contact."""
    normal = hold.normal or (0.0, 0.0, -1.0)
    duration = hold.intervals[0][1]
    impulse = tuple(force_n * duration * value for value in normal)
    return MeasuredContactPreload(
        hold.port_a, hold.port_b, position, normal, impulse,
        (0.0, 0.0, 0.0), duration,
        hold.time_s, hold.time_s + duration,
    )


def _held_pairs(objects, holds, validate_geometry):
    for hold in holds:
        for part in components(objects, (hold,)):
            yield from contacts(part, validate_geometry=validate_geometry)


def measured_preloads(objects, holds=(), load_n=1.0, *,
                      validate_geometry=True, start_s=0.0):
    """Complete measured evidence for every authored contact in every part."""
    found = {}
    for pair in _held_pairs(objects, holds, validate_geometry):
        found[(pair.port_a, pair.port_b)] = MeasuredContactPreload(
            pair.port_a, pair.port_b, pair.position_m,
            (0.0, 0.0, -1.0),
            (0.0, 0.0, -load_n * 0.001), (0.0, 0.0, 0.0),
            0.001, start_s, start_s + 0.001)
    return tuple(found.values())


def chain_objects():
    return (member("A"), member("B"), member("C"))


def chain_holds():
    return (
        hold("B.block.p0", "A.block.p0"),
        hold("C.block.p0", "B.block.p1"),
    )


def bench_objects():
    """One bench with two ports and a block resting on each."""
    return (
        member("bench", plate_scene(points=((0.0, 0.0, 0.0),
                                            (0.1, 0.0, 0.0)))),
        member("A"),
        member("B", position=(0.1, 0.0, 0.0)),
    )


def bench_holds():
    return (
        hold("bench.plate.p0", "A.block.p0"),
        hold("bench.plate.p1", "B.block.p0"),
    )


def split_objects():
    """Two disconnected bench-and-block pairs."""
    return (
        member("bench_a", plate_scene()),
        member("A"),
        member("bench_b", plate_scene()),
        member("B"),
    )


def split_holds():
    return (
        hold("bench_a.plate.p0", "A.block.p0"),
        hold("bench_b.plate.p0", "B.block.p0"),
    )


def silent_member(object_id="silent"):
    """A single axial coordinate held at its point of contact."""
    beam = ElementSpec(
        "beam", "beam", "steel", (.05, .01, .01), boundary="clamped",
        beam_basis="axial", max_modes=1,
        ports=(PortSpec("p0", "point", radius_m=RADIUS_M),),
    )
    hold = JunctionSpec("hold", "glue", ("beam.p0", "Fixed.hold"))
    scene = AssemblySpec(
        (beam,), (hold,), contact_ports=("beam.p0",),
        support_ports=("beam.p0",),
    )
    return GroupObject(object_id, scene, mass_kg=0.05)
