"""Scene template: backed rubber as a compliant shear layer."""
from __future__ import annotations

from ...material.si.catalog import resolve_si_material
from .layer_profile import LayerProfile
from .spec import AssemblySpec, ElementSpec, PortSpec


def _boundary_eta(mat, dims, thickness: float, support: str) -> float:
    if support == "table_resting":
        return mat.loss_factor_eta + 0.004
    if support == "fixed_static":
        return min(0.15, thickness / max(dims))
    raise ValueError(f"backed rubber support {support!r} is not supported")


def backed_rubber_scene(material: str = "silicone",
                        dims_m: tuple[float, float, float] = (
                            0.10, 0.10, 0.005),
                        thickness_m: float | None = None,
                        support: str = "table_resting",
                        load_radius_m: float = 0.02,
                        points: tuple[tuple[float, float, float], ...] = (
                            (0.0, 0.0, 0.0),
                        ),
                        damping_scale: float = 1.0,
                        max_modes: int | None = None) -> AssemblySpec:
    """A nearly incompressible layer on a rigid backing.

    The layer has one shear coordinate. ``load_radius_m`` is the footprint
    of the body pressing the layer; it sets the mobilized depth and the
    coherent half-wave span. The support name selects the legacy boundary
    loss: a resting table adds the material loss plus a fixed joint loss, a
    fixed static support adds the gauge share.
    """
    mat = resolve_si_material(material)
    thickness = thickness_m or dims_m[2]
    mass = mat.density_kg_m3 * dims_m[0] * dims_m[1] * thickness
    profile = LayerProfile(
        load_radius_m=load_radius_m,
        boundary_eta=_boundary_eta(mat, dims_m, thickness, support),
        damping_scale=damping_scale,
        local_mass_kg=mass,
        port_factor=0.5,
        velocity_fraction=1.0 - mat.porosity_fibrous,
        corner_rolloff=True,
    )
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    element = ElementSpec(
        "pad", "layer", material, dims_m, boundary="rigid",
        thickness_m=thickness, ports=ports, max_modes=max_modes,
        profile=profile, layer_basis="shear",
    )
    contact_ports = tuple(f"pad.p{index}" for index in range(len(points)))
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports,
        name="backed_rubber",
    )
