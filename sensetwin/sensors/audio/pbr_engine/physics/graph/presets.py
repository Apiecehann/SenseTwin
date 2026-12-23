"""Parameterized prototype assemblies: a sealed lid and a double panel."""
from __future__ import annotations

from .spec import AssemblySpec, ElementSpec, JunctionSpec, PortSpec
from ...core.constants import C_AIR, RHO_AIR
from ...material.si.catalog import resolve_si_material
from ..bodies import BodyGeometrySpec
from ..modal.plate import _lid_modal_mass


def _plate_geometry(material, dims, thickness, boundary) -> BodyGeometrySpec:
    support = "edge_clamped" if boundary == "clamped" else "free"
    a, b, _ = dims
    return BodyGeometrySpec(
        material.name, "flat_plate", 1.0, (a, b, thickness), thickness, support
    )


def sealed_box_lid(material: str = "hardwood",
                   dims_m: tuple[float, float, float] = (0.30, 0.20, 0.15),
                   thickness_m: float = 0.004,
                   boundary: str = "clamped") -> AssemblySpec:
    """A flexible lid over one sealed low-frequency air cavity."""
    mat = resolve_si_material(material)
    geometry = _plate_geometry(mat, dims_m, thickness_m, boundary)
    panel = _lid_modal_mass(mat, geometry)
    lid = ElementSpec(
        "lid", "plate", material, (dims_m[0], dims_m[1], dims_m[2]),
        boundary=boundary, thickness_m=thickness_m, modal_mass_kg=panel,
        ports=(PortSpec("area", "area"), PortSpec("center", "point")),
        max_modes=1,
    )
    cavity = ElementSpec(
        "cavity", "air_volume", material, dims_m,
        ports=(PortSpec("piston", "area"),),
    )
    glue = JunctionSpec("lid_air", "glue", ("lid.area", "cavity.piston"))
    return AssemblySpec(
        (lid, cavity), (glue,), contact_ports=("lid.center",),
        name="sealed_box_lid",
    )


def double_panel(material: str = "hardwood",
                 dims_m: tuple[float, float] = (0.50, 0.40),
                 thickness_m: float = 0.003,
                 gap_m: float = 0.05,
                 boundary: str = "simply_supported") -> AssemblySpec:
    """Two plates coupled by the compliance of a sealed air gap."""
    a, b = dims_m
    area = a * b
    compliance = RHO_AIR * C_AIR ** 2 * area / gap_m
    ports = (PortSpec("area", "area"), PortSpec("center", "point"))
    front = ElementSpec(
        "front", "plate", material, (a, b, thickness_m), boundary=boundary,
        thickness_m=thickness_m, ports=ports, max_modes=1,
    )
    back = ElementSpec(
        "back", "plate", material, (a, b, thickness_m), boundary=boundary,
        thickness_m=thickness_m, ports=ports, max_modes=1,
    )
    spring = JunctionSpec(
        "air_gap", "spring", ("front.area", "back.area"),
        stiffness_n_m=float(compliance),
    )
    return AssemblySpec(
        (front, back), (spring,), contact_ports=("front.center",),
        name="double_panel",
    )


def guitar_body(top_material: str = "hardwood",
                bottom_material: str = "hardwood",
                rim_material: str = "hardwood",
                body_dims_m: tuple[float, float] = (0.50, 0.38),
                rim_height_m: float = 0.11,
                rim_radius_m: float = 0.19,
                top_thickness_m: float = 0.0025,
                back_thickness_m: float = 0.0028,
                cavity_volume_m3: float = 0.010,
                neck_dims_m: tuple[float, float, float] = (0.08, 0.05, 0.05),
                ) -> AssemblySpec:
    """A top, back, rim, cavity compliance and soundhole air plug."""
    width, depth = body_dims_m
    height = rim_height_m
    from ..modal.shell import shell_orders
    from ...material.si.catalog import resolve_si_material

    radius = rim_radius_m
    mat = resolve_si_material(rim_material)
    orders = shell_orders(radius, height, .003, mat.poisson)
    samples = 2 * (int(orders[-1]) + 1)
    top = ElementSpec(
        "top", "plate", top_material, (width, depth, height),
        boundary="simply_supported", thickness_m=top_thickness_m,
        ports=(PortSpec("bridge", "point", position=(0.0, -0.12, 0.0)),
               PortSpec("edge", "ring", radius_m=radius, samples=samples),
               PortSpec("area", "area")),
    )
    back = ElementSpec(
        "back", "plate", bottom_material, (width, depth, height),
        boundary="simply_supported", thickness_m=back_thickness_m,
        ports=(PortSpec("edge", "ring", radius_m=radius, samples=samples),
               PortSpec("area", "area")),
    )
    rim = ElementSpec(
        "rim", "shell", rim_material, (radius, height, 0.003),
        thickness_m=0.003,
        ports=(PortSpec("top_edge", "ring", position=(0.0, 0.0, height),
                        radius_m=radius, samples=samples),
               PortSpec("back_edge", "ring", position=(0.0, 0.0, 0.0),
                        radius_m=radius, samples=samples),
               PortSpec("neck_block", "point", position=(radius, 0.0, 0.0))),
    )
    neck = ElementSpec(
        "neck_air", "duct", "air", neck_dims_m,
        ports=(PortSpec("cavity", "volume"),),
        # The cavity side is a pressure boundary, so only the outer mouth
        # radiates; a free plug would take the default (1, -1) dipole.
        duct_mouths=(0.0, 1.0),
    )
    junctions = (
        JunctionSpec("top_rim", "glue", ("top.edge", "rim.top_edge")),
        JunctionSpec("back_rim", "glue", ("back.edge", "rim.back_edge")),
        JunctionSpec("cavity", "fluid",
                     ("top.area", "back.area", "neck_air.cavity"),
                     volume_m3=cavity_volume_m3,
                     fluid_damping_pa_s_m3=600.0,
                     signs=(1.0, 1.0, -1.0)),
        JunctionSpec("hold", "glue", ("rim.neck_block", "Fixed.hold")),
    )
    return AssemblySpec(
        (top, back, rim, neck), junctions,
        contact_ports=("top.bridge",), name="guitar_body",
    )
