"""Authored rectangular frame geometry and its four edge interfaces."""
from __future__ import annotations

from dataclasses import replace

from .frame3d_geometry import edges
from .spec import ElementSpec, PortSpec


def frame_element(material: str, width_m: float, height_m: float,
                  section_m: float, *, samples: int = 8,
                  section_area_m2: float | None = None,
                  element_id: str = "frame") -> ElementSpec:
    """One rigid frame with matching sampled lines on all four edges."""
    ports = (
        PortSpec("bottom", "line", position=(0.0, -height_m / 2.0, 0.0),
                 direction=(1.0, 0.0, 0.0), length_m=width_m,
                 samples=samples),
        PortSpec("top", "line", position=(0.0, height_m / 2.0, 0.0),
                 direction=(1.0, 0.0, 0.0), length_m=width_m,
                 samples=samples),
        PortSpec("left", "line", position=(-width_m / 2.0, 0.0, 0.0),
                 direction=(0.0, 1.0, 0.0), length_m=height_m,
                 samples=samples),
        PortSpec("right", "line", position=(width_m / 2.0, 0.0, 0.0),
                 direction=(0.0, 1.0, 0.0), length_m=height_m,
                 samples=samples),
    )
    return ElementSpec(
        element_id, "frame", material, (width_m, height_m, section_m),
        thickness_m=section_m, ports=ports, max_modes=3,
        section_area_m2=section_area_m2,
    )


def frame3d_element(material: str, dims_m: tuple[float, float, float],
                    section_m: tuple[float, float], *, elastic: bool = False,
                    samples: int = 8,
                    element_id: str = "frame3d") -> ElementSpec:
    """One rigid or elastic cage with an interface on every box face edge."""
    kind = "frame_line" if elastic else "line"
    ports = tuple(
        replace(edge.frame, kind=kind, samples=samples)
        for edge in edges(dims_m)
    )
    return ElementSpec(
        element_id, "frame3d", material, dims_m, ports=ports,
        section_dims_m=section_m, elastic_frame=elastic, max_modes=48,
    )
