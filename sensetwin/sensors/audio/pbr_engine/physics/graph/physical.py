"""Physical identities before reduction, solver selection or time stepping."""

from dataclasses import dataclass

from ..string_bridge import Load
from ..string_mesh import Body
from .instrument import (
    BridgePort, InstrumentGraph, PickContact, Saddle, StringElement,
)
from .pose import port_group_normal, port_group_position
from .spec import AssemblySpec, JunctionSpec


@dataclass(frozen=True)
class Anchor:
    """Reference frame in assembly coordinates."""

    id: str
    position_m: tuple[float, float, float]
    normal: tuple[float, float, float] = (0., 0., 1.)
    direction: tuple[float, float, float] = (1., 0., 0.)


@dataclass(frozen=True)
class PrescribedMotion:
    """Externally driven anchors with session-owned histories."""

    anchors: tuple[Anchor, ...] = ()


@dataclass(frozen=True)
class Fixed(PrescribedMotion):
    """Prescribed zero motion in the assembly frame."""


@dataclass(frozen=True)
class Mount:
    """Glue or spring from a structural port to a prescribed anchor.

    Channels use the anchor frame. Offsets are in metres or radians,
    in channel order. Empty offsets denote zero assembled displacement.
    """

    edge: JunctionSpec
    channels: tuple[str, ...] = ("normal",)
    offsets: tuple[float, ...] = ()


@dataclass(frozen=True)
class ModalBody:
    """Dry mass-normalized modes and globally named xyz velocity traces."""

    id: str
    body: Body
    ports: tuple[BridgePort, ...]


@dataclass(frozen=True)
class DynamicContact:
    """Ordered pair of structural ports for timed contact evidence."""

    id: str
    first: str
    second: str


@dataclass(frozen=True)
class AcousticLoad:
    """Signed trace on the named modal body and its sole acoustic state."""

    id: str
    body: str
    load: Load


@dataclass(frozen=True)
class Interaction:
    id: str
    pick: PickContact


@dataclass(frozen=True)
class PhysicalGraph:
    """A saddle is identified by its string, independently of order."""

    structure: AssemblySpec | None = None
    fixed: Fixed = Fixed()
    restraints: tuple[Mount, ...] = ()
    contacts: tuple[DynamicContact, ...] = ()
    bodies: tuple[ModalBody, ...] = ()
    strings: tuple[StringElement, ...] = ()
    saddles: tuple[Saddle, ...] = ()
    picks: tuple[Interaction, ...] = ()
    loads: tuple[AcousticLoad, ...] = ()
    prescribed: PrescribedMotion = PrescribedMotion()

    def __post_init__(self):
        from .validate_physical import validate_physical

        if type(self.fixed) is not Fixed:
            raise ValueError("expected Fixed anchors")
        if type(self.prescribed) is not PrescribedMotion:
            raise ValueError("expected PrescribedMotion anchors")
        validate_physical(self)

    @property
    def elements(self):
        return () if self.structure is None else self.structure.elements

    @property
    def ports(self):
        return {f"{e.id}.{p.id}": p for e in self.elements for p in e.ports}

    @property
    def junctions(self):
        """Structural connections remaining after mount resolution."""
        return tuple(j for j in self._edges if not j.fixed_endpoint)

    @property
    def _edges(self):
        return () if self.structure is None else self.structure.junctions

    def supports(self) -> tuple[Fixed, tuple[Mount, ...]]:
        """Resolve fixed endpoints at the placed structural ports."""
        ports = self.ports
        inline = tuple(j for j in self._edges if j.fixed_endpoint)
        anchors = tuple(_fixed_anchor(j, ports) for j in inline)
        fixed = Fixed(self.fixed.anchors + anchors)
        return fixed, self.restraints + tuple(map(Mount, inline))

    def anchors(self, fixed):
        """Qualified endpoints mapped to their physical reference frames."""
        return {
            **{f"Fixed.{a.id}": a for a in fixed.anchors},
            **{f"PrescribedMotion.{a.id}": a
               for a in self.prescribed.anchors},
        }

    @classmethod
    def from_instrument(cls, graph: InstrumentGraph, body_id="body"):
        """Retain the original mode basis, trace names and load order."""
        loads = tuple(AcousticLoad(f"load.{i}", body_id, load)
                      for i, load in enumerate(graph.loads))
        return cls(
            bodies=(ModalBody(body_id, graph.body, graph.ports),),
            strings=graph.strings, saddles=graph.saddles,
            picks=(Interaction("pick", graph.pick),), loads=loads,
        )


def _fixed_anchor(edge, ports):
    ref, endpoint = edge.ports
    name = endpoint.removeprefix("Fixed.")
    port = ports[ref]
    normal = port_group_normal(port)
    # A scalar port supplies only a normal. Complete its frame stably.
    axis = min(range(3), key=lambda i: abs(normal[i]))
    tangent = tuple(float(i == axis) for i in range(3))
    return Anchor(name, port_group_position(port), normal, tangent)
