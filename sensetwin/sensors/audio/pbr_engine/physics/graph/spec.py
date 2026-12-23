"""Assembly graph vocabulary: elements, ports, junctions and the spec."""
from __future__ import annotations

from dataclasses import dataclass

from .contact_profile import ContactProfile
from .drive_profile import DriveProfile
from .layer_profile import LayerProfile
from .plate_profile import PlateProfile


ELEMENT_KINDS = frozenset(
    {"plate", "shell", "cap", "solid", "rod", "beam", "thick_plate",
     "porous", "layer", "wall", "air_volume", "air_column", "duct", "frame",
     "frame3d"}
)
JUNCTION_KINDS = frozenset(
    {"glue", "spring", "fluid", "support", "line_support",
     "line_contact", "contact", "ring_contact"}
)
PORT_KINDS = frozenset({"point", "area", "ring", "line", "volume",
                        "frame_line"})
BOUNDARIES = frozenset({"simply_supported", "clamped", "free", "rigid"})


class AssemblySpecError(ValueError):
    """An assembly spec that cannot be compiled into a physical model."""


@dataclass(frozen=True)
class PortSpec:
    """A named place on an element where a junction or contact acts."""

    id: str
    kind: str
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    radius_m: float | None = None
    area_m2: float | None = None
    samples: int = 8
    direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    length_m: float | None = None
    line_stiffness_n_m2: float | None = None
    """A line port's foundation stiffness per unit length, stated by the
    scene from its own bearing formula. ``None`` is a rigid far side."""
    footing: bool = False
    """A support-only port: it carries the body's rigid footing, not its bulk
    motion, because the family's own support rows are a lumped foundation."""
    footprint_radius_m: float | None = None
    """Half-width of a rectangular boundary point's local C2 contact mode."""
    group_position: tuple[float, float, float] | None = None
    group_normal: tuple[float, float, float] | None = None
    group_direction: tuple[float, float, float] | None = None
    cell_m: tuple[float, float] | None = None
    """Representative face extents of a distributed point sample."""


@dataclass(frozen=True)
class ElementSpec:
    """One physical component and the ports other components may reach."""

    id: str
    kind: str
    material: str
    dims_m: tuple[float, float, float]
    boundary: str = "simply_supported"
    thickness_m: float | None = None
    modal_mass_kg: float | None = None
    ports: tuple[PortSpec, ...] = ()
    max_modes: int | None = None
    """Finite reference size. Automatic builders refine when omitted."""
    profile: PlateProfile | LayerProfile | None = None
    drive: DriveProfile | None = None
    planform: str = "rectangular"
    solid_basis: str = "block"
    beam_basis: str = "bending"
    layer_basis: str = "shear"
    duct_mouths: tuple[float, float] = (-1.0, 1.0)
    face_receiver: tuple[float, float, float] | None = None
    face_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    face_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    environment: str = ""
    rigid_body: bool = False
    # Explicit physical normal/tangent traction channels on rigid plates and
    # blocks. Legacy scalar port maps and all default scenes stay unchanged.
    vector_traction: bool = False
    rigid_mass_kg: float | None = None
    resting: bool = False
    support_material: str = ""
    support_bending_n_m: float | None = None
    support_areal_mass_kg_m2: float | None = None
    rim_orders: tuple[int, ...] = ()
    """Circumferential harmonics a named boundary ring may carry."""
    frame_boundary: bool = False
    """Named edges use the plate's shared rigid-body traces, not line lifts."""
    parallel_damping_ns_m: float = 0.0
    """Parallel dashpot referred to each physical modal coordinate."""
    structural_damping_scale: float = 1.0
    """Scale material/boundary loss before adding parallel dashpot loss."""
    section_area_m2: float | None = None
    """A frame's physical section area; None keeps its square default."""
    section_dims_m: tuple[float, float] | None = None
    """A frame3d's rectangular section width and height."""
    elastic_frame: bool = False
    """Whether a frame3d carries elastic rail coordinates or only rigidity."""
    group_face_position: tuple[float, float, float] | None = None
    group_face_normal: tuple[float, float, float] | None = None
    group_face_rotation: tuple[tuple[float, ...], ...] | None = None
    group_face_receiver: tuple[float, float, float] | None = None
    grain_axis: int | None = None
    """Local x/y/z wood-grain axis; None keeps descending length order."""


@dataclass(frozen=True)
class JunctionSpec:
    """A kinematic constraint or an energy block between element ports."""

    id: str
    kind: str
    ports: tuple[str, ...]
    stiffness_n_m: float | None = None
    damping_ns_m: float | None = None
    volume_m3: float | None = None
    signs: tuple[float, ...] = ()
    contact_profile: ContactProfile | None = None
    inertance_kg_m4: float | None = None
    line_stiffness_n_m2: float | None = None
    line_damping_ns_m2: float | None = None
    # Finite, dissipative linearization of a slipping tangential contact.
    # Both are authored from measured preload/slip; this is not a no-slip row.
    tangential_stiffness_n_m: float | None = None
    tangential_damping_ns_m: float | None = None
    fluid_damping_pa_s_m3: float | None = None

    @property
    def fixed_endpoint(self) -> bool:
        return (self.kind == "glue" and len(self.ports) == 2
                and self.ports[1].startswith("Fixed."))

    @property
    def supports_structure(self) -> bool:
        return self.fixed_endpoint or self.kind in {"support", "line_support"}


@dataclass(frozen=True)
class AssemblySpec:
    """An authored topology compiled into one modal bank."""

    elements: tuple[ElementSpec, ...]
    junctions: tuple[JunctionSpec, ...]
    contact_ports: tuple[str, ...] = ()
    support_ports: tuple[str, ...] = ()
    name: str = ""

    def __post_init__(self) -> None:
        from .validate import validate_spec

        validate_spec(self)
        from .contact_patch import validate_spec_contacts

        validate_spec_contacts(self)


def split_port_ref(ref: str) -> tuple[str, str]:
    """Split ``element.port`` into its two identifiers.

    The split is at the last separator, because a group member's element is
    named ``object.element``: its reference ``object.element.port`` carries
    one more level than a single object's.
    """
    element_id, separator, port_id = ref.rpartition(".")
    if not separator or not element_id or not port_id:
        raise AssemblySpecError(
            f"Port reference must be 'element.port', got {ref!r}"
        )
    return element_id, port_id


def port_index(spec: AssemblySpec) -> dict[str, str]:
    """Map every ``element.port`` reference to its port kind."""
    return {
        f"{element.id}.{port.id}": port.kind
        for element in spec.elements
        for port in element.ports
    }
