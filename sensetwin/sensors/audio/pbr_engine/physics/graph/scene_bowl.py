"""Bowl scene: one spherical-cap shell with strike and rim ports."""
from __future__ import annotations

import math

from ...material.si.catalog import resolve_si_material
from ..modal.shell import shell_orders
from .drive_profile import DriveProfile
from .spec import AssemblySpec, ElementSpec, PortSpec


def _cap_mass(mat, radius_m: float, height_m: float,
              thickness_m: float) -> float:
    """The cap's wall mass, the local mass a free body refers its drive to."""
    for name, value in (("radius_m", radius_m), ("height_m", height_m),
                        ("thickness_m", thickness_m)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"Bowl {name} must be positive")
    cap_radius = (radius_m * radius_m + height_m * height_m) / (2.0 * height_m)
    area = 2.0 * math.pi * cap_radius * height_m
    return mat.density_kg_m3 * area * thickness_m


def _drive_mass(mass, reference):
    return mass if reference is None else reference


def bowl_scene(material: str = "ceramic",
               radius_m: float = 0.08,
               height_m: float = 0.04,
               thickness_m: float = 0.004,
               boundary: str = "free",
               points: tuple[tuple[float, float, float], ...] = (
                   (0.08, 0.0, 0.04),
               ),
               max_modes: int | None = None,
               local_mass_kg: float | None = None,
               resolved_contact: bool = False,
               support_material: str = "") -> AssemblySpec:
    """A thin-walled bowl expressed as one spherical-cap shell.

    The point positions are in bowl coordinates: the lip is at
    ``z = height_m`` and the pole at ``z = 0``. A free cap keeps the
    legacy free-lip model; ``clamped`` imposes a node at the lip. A cap
    whose scene says it rests is the free lip plus the foot the resting
    base forms, and ``support_material`` is the table that foot stands on.

    The cap states the shell family's point drive: the circumferential
    coherence of each ring family, half of it on the axial family, and the
    gauge share of the axisymmetric breath.
    """
    mat = resolve_si_material(material)
    if boundary not in {"free", "clamped", "table_resting"}:
        raise ValueError(f"Bowl boundary {boundary!r} is not supported")
    mass = _cap_mass(mat, radius_m, height_m, thickness_m)
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    orders = shell_orders(radius_m, height_m, thickness_m, mat.poisson)
    ports += (
        PortSpec("rim", "ring", position=(0.0, 0.0, height_m),
                 radius_m=radius_m, samples=2 * (int(orders[-1]) + 1)),
    )
    drive = DriveProfile(
        local_mass_kg=_drive_mass(mass, local_mass_kg),
        weight_rule="shell",
        resolved_contact=resolved_contact,
        axisymmetric_weight=thickness_m / radius_m,
    )
    resting = boundary == "table_resting"
    element = ElementSpec(
        "bowl", "cap", material,
        (radius_m, height_m, thickness_m),
        boundary="clamped" if boundary == "clamped" else "free",
        thickness_m=thickness_m, resting=resting,
        support_material=support_material,
        ports=ports, max_modes=max_modes, drive=drive,
    )
    contact_ports = tuple(
        f"bowl.p{index}" for index in range(len(points))
    )
    # The lip is what another object can rest against. A bowl that rests on
    # a table states that foot through its own shell model, not as a port.
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports + ("bowl.rim",),
        name="thin_bowl",
    )
