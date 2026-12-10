"""Opt the six panels of a box into one three-dimensional cage."""
from __future__ import annotations

from dataclasses import replace

from .frame3d_geometry import edges
from .scene_frame import frame3d_element
from .spec import JunctionSpec


def with_frame3d(panels, material, dims, section_m, elastic):
    """Bind every panel edge to its matching rigid or elastic cage line."""
    layout = edges(dims)
    kind = "frame_line" if elastic else "line"
    by_panel = {
        panel.id: tuple(
            replace(edge.plate, kind=kind) for edge in layout
            if edge.panel_id == panel.id)
        for panel in panels
    }
    framed = tuple(
        replace(panel, rigid_body=True, frame_boundary=True,
                ports=panel.ports + by_panel[panel.id])
        for panel in panels
    )
    frame = frame3d_element(
        material, dims, section_m, elastic=elastic, element_id="frame3d")
    junctions = tuple(
        JunctionSpec(f"frame_{edge.panel_id}_{edge.plate.id}", "glue",
                     (f"{edge.panel_id}.{edge.plate.id}",
                      f"frame3d.{edge.port_id}"))
        for edge in layout
    )
    return framed + (frame,), junctions
