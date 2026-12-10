"""Bowl scene: one spherical-cap shell with strike and rim ports."""
from __future__ import annotations

from .spec import AssemblySpec, ElementSpec, PortSpec


def bowl_scene(material: str = "ceramic",
               radius_m: float = 0.08,
               height_m: float = 0.04,
               thickness_m: float = 0.004,
               boundary: str = "free",
               points: tuple[tuple[float, float, float], ...] = (
                   (0.08, 0.0, 0.04),
               ),
               max_modes: int = 12) -> AssemblySpec:
    """A thin-walled bowl expressed as one spherical-cap shell.

    The point positions are in bowl coordinates: the lip is at
    ``z = height_m`` and the pole at ``z = 0``. A free cap keeps the
    legacy free-lip model; ``clamped`` imposes a node at the lip. A bowl
    resting on a table is the free cap plus a ``support`` junction at
    the foot, not a separate boundary.
    """
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    ports += (
        PortSpec("rim", "ring", position=(0.0, 0.0, height_m),
                 radius_m=radius_m, samples=8),
    )
    element = ElementSpec(
        "bowl", "cap", material,
        (radius_m, height_m, thickness_m),
        boundary=boundary, thickness_m=thickness_m,
        ports=ports, max_modes=max_modes,
    )
    contact_ports = tuple(
        f"bowl.p{index}" for index in range(len(points))
    )
    # The lip is what another object can rest against. The foot is not a
    # declared port yet: a resting bowl's contact is the stage that adds it.
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports + ("bowl.rim",),
        name="thin_bowl",
    )
