"""A pad stated as a regular lattice rather than as a mesh: its cell count, its nodes, its tets and its dots.

The second source of the same :class:`~hardware.sensors.pad_mesh.PadRig`, so that a resolution is eight numbers rather
than a mesher's output — and the form this repository ships a pad as.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from hardware.sensors.pad_constants import (
    PAD_LATTICE_CELLS,
    PAD_MARKER_EXTENT_M,
    PAD_MARKER_SIDE,
    PAD_MOUNT_HALF_EXTENT_M,
    PAD_SHOULDER_M,
    PAD_SIDE_M,
    PAD_THICKNESS_M,
)
from hardware.sensors.pad_mesh import PadFabrication, PadMesh, PadRig
from hardware.sensors.pad_topology import boundary_faces


# ------------------------------------------------------------------------------------------------------------
# A pad stated as a lattice: the second source of the same rig.
# ------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LatticeSpec:
    """A pad stated as a regular lattice rather than as a mesh: how many cells, and the pad's own three sizes.

    The whole of what a lattice pad is, so that the eight numbers a file states are the eight numbers a rig is built
    from — and so that a study that wants a finer gel states a bigger :attr:`cells` rather than meshing one.

    Attributes:
        cells: Cells across the pad's side [-], which fixes the in-plane cell at ``side / cells``.
        side: The pad's side [m], which is its contact face's.
        thickness: The distance from the contact face to the mounting face [m].
        shoulder: How far the pad is at its full ``side`` before the stem narrows [m].
        mount_half_extent: Half the mounting face's side [m]; see :data:`PAD_MOUNT_HALF_EXTENT_M`.
        layers: ``(below, above)``: how many cells of the same height the pad has below the shoulder and above it [-].
            One and one on the shipped pad, so the exposed gel the camera reads is one cell thick and the glued stem is
            one more. The count is not free: it has to be ``cells / 13.46`` for the cells to be cubic, and the four
            candidates that satisfy that at a sane particle count are 13/1, 14/1, 27/2 and 40/3
            (:data:`PAD_LATTICE_CELLS`).
        marker_side: Dots on a side of the marker grid [-].
        marker_half_extent: Half the marker grid's side [m]; see :data:`PAD_MARKER_EXTENT_M`.
    """

    cells: int = PAD_LATTICE_CELLS
    side: float = PAD_SIDE_M
    thickness: float = PAD_THICKNESS_M
    shoulder: float = PAD_SHOULDER_M
    mount_half_extent: float = PAD_MOUNT_HALF_EXTENT_M
    layers: tuple[int, int] = (1, 1)
    marker_side: int = PAD_MARKER_SIDE
    marker_half_extent: float = PAD_MARKER_EXTENT_M
    # Optional rectangular overrides (None -> symmetric square pad, 100% backward compatible)
    cells_y: int | None = None
    side_y: float | None = None
    mount_half_extent_y: float | None = None
    marker_rows: int | None = None
    marker_half_extent_y: float | None = None
    split: str = "5tet"

    @property
    def effective_cells_y(self) -> int:
        return int(self.cells if self.cells_y is None else self.cells_y)

    @property
    def effective_side_y(self) -> float:
        return float(self.side if self.side_y is None else self.side_y)

    @property
    def effective_mount_half_extent_y(self) -> float:
        return float(self.mount_half_extent if self.mount_half_extent_y is None else self.mount_half_extent_y)

    @property
    def effective_marker_rows(self) -> int:
        return int(self.marker_side if self.marker_rows is None else self.marker_rows)

    @property
    def effective_marker_half_extent_y(self) -> float:
        return float(self.marker_half_extent if self.marker_half_extent_y is None else self.marker_half_extent_y)

    @property
    def cell(self) -> float:
        """The in-plane cell [m] — the number the lattice is *for*, and the one its own three directions share."""
        return self.side / self.cells

    def levels(self) -> np.ndarray:
        """Returns the ``z`` of every layer's own node plane [m], from the contact face up [-].

        Two even spacings of the shoulder and two of the stem, because the pad's own two sizes are not in the ratio its
        layer count is: 2.9713 mm and 2.954 mm are what the shoulder and the stem are, and holding both is what keeps
        the pad's thickness and its shoulder exactly Taccel's. The price is stated in :func:`lattice_pad`: on the
        shipped pad every cell is cubic to **4.00 %**, and no cell is off by more in more than one direction.
        """
        below, above = (int(count) for count in self.layers)
        lower = np.arange(below + 1) * (self.shoulder / below)
        upper = self.shoulder + np.arange(1, above + 1) * ((self.thickness - self.shoulder) / above)
        return np.concatenate([lower, upper])

    def half_widths(self) -> np.ndarray:
        """Returns the x half-width of the pad at each of :meth:`levels` [m]."""
        z = self.levels()
        half = self.side / 2.0
        taper = (z - self.shoulder) / (self.thickness - self.shoulder)
        return np.where(z <= self.shoulder, half, half + taper * (self.mount_half_extent - half))

    def half_widths_y(self) -> np.ndarray:
        """Returns the y half-width of the pad at each of :meth:`levels` [m]."""
        z = self.levels()
        half = self.effective_side_y / 2.0
        taper = (z - self.shoulder) / (self.thickness - self.shoulder)
        return np.where(z <= self.shoulder, half, half + taper * (self.effective_mount_half_extent_y - half))

    def stated(self) -> dict[str, Any]:
        """Returns the spec as the JSON body a lattice asset file holds [-], which is what :func:`read_pad` reads back."""
        out: dict[str, Any] = {
            "cells": int(self.cells),
            "side_m": float(self.side),
            "thickness_m": float(self.thickness),
            "shoulder_m": float(self.shoulder),
            "mount_half_extent_m": float(self.mount_half_extent),
            "layers": [int(count) for count in self.layers],
            "marker_side": int(self.marker_side),
            "marker_half_extent_m": float(self.marker_half_extent),
        }
        if self.cells_y is not None:
            out["cells_y"] = int(self.cells_y)
        if self.side_y is not None:
            out["side_y_m"] = float(self.side_y)
        if self.mount_half_extent_y is not None:
            out["mount_half_extent_y_m"] = float(self.mount_half_extent_y)
        if self.marker_rows is not None:
            out["marker_rows"] = int(self.marker_rows)
        if self.marker_half_extent_y is not None:
            out["marker_half_extent_y_m"] = float(self.marker_half_extent_y)
        if str(self.split) != "5tet":
            out["split"] = str(self.split)
        return out

    @classmethod
    def from_stated(cls, stated: Mapping[str, Any]) -> "LatticeSpec":
        """Returns the spec a lattice asset file states, refusing one whose own numbers could not be a pad.

        Raises:
            ValueError: If a count is not positive, a size is not, or the shoulder is not inside the pad.
        """
        spec = cls(
            cells=int(stated["cells"]),
            side=float(stated["side_m"]),
            thickness=float(stated["thickness_m"]),
            shoulder=float(stated["shoulder_m"]),
            mount_half_extent=float(stated["mount_half_extent_m"]),
            layers=tuple(int(count) for count in stated.get("layers", (2, 2))),  # type: ignore[arg-type]
            marker_side=int(stated.get("marker_side", PAD_MARKER_SIDE)),
            marker_half_extent=float(stated.get("marker_half_extent_m", PAD_MARKER_EXTENT_M)),
            cells_y=None if stated.get("cells_y") is None else int(stated["cells_y"]),
            side_y=None if stated.get("side_y_m") is None else float(stated["side_y_m"]),
            mount_half_extent_y=(
                None if stated.get("mount_half_extent_y_m") is None else float(stated["mount_half_extent_y_m"])
            ),
            marker_rows=None if stated.get("marker_rows") is None else int(stated["marker_rows"]),
            marker_half_extent_y=(
                None if stated.get("marker_half_extent_y_m") is None else float(stated["marker_half_extent_y_m"])
            ),
            split=str(stated.get("split", "5tet")),
        )
        if spec.cells < 1 or spec.effective_cells_y < 1 or spec.marker_side < 2 or spec.effective_marker_rows < 2 or min(spec.layers) < 1:
            raise ValueError(
                f"a lattice pad is cells/marker_side/layers of at least 1/2/1, and this one states "
                f"{spec.cells}x{spec.effective_cells_y}/{spec.marker_side}x{spec.effective_marker_rows}/{spec.layers}"
            )
        if (
            not 0.0 < spec.shoulder < spec.thickness
            or spec.side <= 0.0
            or spec.effective_side_y <= 0.0
            or spec.mount_half_extent <= 0.0
            or spec.effective_mount_half_extent_y <= 0.0
        ):
            raise ValueError(
                f"a pad's shoulder is inside it and its sizes are positive, and this one states a "
                f"{spec.side * 1e3:.4f}x{spec.effective_side_y * 1e3:.4f} mm face, a {spec.thickness * 1e3:.4f} mm thickness, "
                f"a {spec.shoulder * 1e3:.4f} mm shoulder and a {spec.mount_half_extent * 1e3:.4f} mm mount half-extent"
            )
        return spec


def lattice_tets(cells: int, layers: int, cells_y: int | None = None, *, split: str = "5tet") -> np.ndarray:
    """Returns the tets of a ``cells x cells x layers`` lattice [-]: **Newton's own five per cell**.

    ``ModelBuilder.add_soft_grid`` is the same decomposition, and taking it rather than inventing one is the whole point
    of this function: it is the tetrahedralisation the solver this tier runs was measured on, it is **conforming** (two
    cells that share a face agree on that face's diagonal), and it alternates with the cell's parity, which is what
    makes the shared face's diagonal agree in the first place.

    The flat index of the node at integer ``(x, y, z)`` is ``(cells + 1)^2 * z + (cells + 1) * y + x`` — ``x`` fastest —
    which is that same function's ``grid_index``; :func:`lattice_vertices` lays its nodes out to match.

    Args:
        cells: Cells on a side [-] — the lattice is square in the plane.
        layers: Cells through the thickness [-].

    Returns:
        ``(5 * cells^2 * layers, 4)`` int32 vertex indices [-], every tet positively oriented for its own node
        positions.
    """
    cx = int(cells)
    cy = int(cx if cells_y is None else cells_y)
    nx = cx + 1
    ny = cy + 1
    z, y, x = np.meshgrid(np.arange(layers), np.arange(cy), np.arange(cx), indexing="ij")
    x, y, z = x.ravel(), y.ravel(), z.ravel()

    def node(dx: int, dy: int, dz: int) -> np.ndarray:
        return (nx * ny) * (z + dz) + nx * (y + dy) + (x + dx)

    if str(split) == "6tet":
        # Uniform Kuhn (Freudenthal) 6-tet triangulation: every cell shares the (0,0,0)->(1,1,1) diagonal,
        # giving 100% identical vertex valence and stiffness across the entire coat (zero 5-tet parity checkerboard!).
        p000, p100 = node(0, 0, 0), node(1, 0, 0)
        p010, p110 = node(0, 1, 0), node(1, 1, 0)
        p001, p101 = node(0, 0, 1), node(1, 0, 1)
        p011, p111 = node(0, 1, 1), node(1, 1, 1)
        # All 6 tetrahedra positively oriented: det([b-a, c-a, d-a]) == +1 > 0
        kuhn = (
            (p000, p100, p110, p111),
            (p000, p110, p010, p111),
            (p000, p010, p011, p111),
            (p000, p011, p001, p111),
            (p000, p001, p101, p111),
            (p000, p101, p100, p111),
        )
        slots = [np.stack(tet, axis=-1) for tet in kuhn]
        return np.stack(slots, axis=1).reshape(-1, 4).astype(np.int32)

    v0, v1, v3, v4 = node(0, 0, 0), node(1, 0, 0), node(0, 0, 1), node(0, 1, 0)
    v2, v5, v6, v7 = node(1, 0, 1), node(1, 1, 0), node(1, 1, 1), node(0, 1, 1)
    odd = ((x & 1) ^ (y & 1) ^ (z & 1)).astype(bool)
    corners = (
        ((v0, v1, v4, v3), (v1, v2, v5, v0)),
        ((v2, v3, v6, v1), (v3, v0, v7, v2)),
        ((v5, v4, v1, v6), (v4, v7, v0, v5)),
        ((v7, v6, v3, v4), (v6, v5, v2, v7)),
        ((v4, v1, v6, v3), (v5, v2, v7, v0)),
    )
    slots = [
        np.where(odd[:, None], np.stack(when_odd, axis=-1), np.stack(when_even, axis=-1))
        for when_odd, when_even in corners
    ]
    return np.stack(slots, axis=1).reshape(-1, 4).astype(np.int32)


def lattice_vertices(spec: LatticeSpec) -> tuple[np.ndarray, np.ndarray]:
    """Returns the lattice's nodes and, beside each one, the layer it is on [-].

    Node ``(x, y, k)`` sits at ``(x / cells * 2 - 1) * half_widths[k]`` in the plane and at ``levels[k]`` through it, so
    the stem's own walls converge and each layer is square. Its flat index is ``k * (cells + 1)^2 + y * (cells + 1) + x``
    — the order :func:`lattice_tets` names its corners in.

    Args:
        spec: The pad's own numbers.

    Returns:
        ``(vertices, layer)``: ``(n, 3)`` float64 positions [m] and ``(n,)`` int32 layer indices [-].
    """
    cx = int(spec.cells)
    cy = int(spec.effective_cells_y)
    ux = np.arange(cx + 1) / cx * 2.0 - 1.0
    uy = np.arange(cy + 1) / cy * 2.0 - 1.0
    gx, gy = np.meshgrid(ux, uy, indexing="xy")
    levels = spec.levels()
    wx = spec.half_widths()
    wy = spec.half_widths_y()
    nodes = [
        np.stack([gx.ravel() * hx, gy.ravel() * hy, np.full(gx.size, z)], axis=-1)
        for z, hx, hy in zip(levels, wx, wy)
    ]
    return np.concatenate(nodes, axis=0), np.repeat(np.arange(levels.size, dtype=np.int32), gx.size)


def marker_grid(side: int, half_extent: float, *, rows: int | None = None, half_extent_y: float | None = None) -> np.ndarray:
    """Returns the dots of a marker grid [m] at ``z = 0``, in the order Taccel's own fabricated grid is in.

    An ``side x side`` grid over ``+/- half_extent``, both ends included, with ``x`` the outer index and ``y`` the inner
    one: measured on the shipped pad, its 64 markers run ``(-13.3, -13.3)``, ``(-13.3, -9.5)`` ... — one fixed column,
    every row — so this reproduces the fabricator's own layout and not merely its extent.

    Args:
        side: Dots on a side [-].
        half_extent: Half the grid's side [m].

    Returns:
        ``(side * side, 3)`` float64 positions [m].
    """
    if rows is None and half_extent_y is None:
        axis = np.linspace(-half_extent, half_extent, int(side))
        x, y = np.meshgrid(axis, axis, indexing="ij")
        return np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=-1)
    n_cols = int(side)
    n_rows = int(side if rows is None else rows)
    hy = float(half_extent if half_extent_y is None else half_extent_y)
    ax_x = np.linspace(-float(half_extent), float(half_extent), n_cols)
    ax_y = np.linspace(-hy, hy, n_rows)
    # Row-major (row, col) matching TaximOpticalModel (rows, cols) marker layout!
    yy, xx = np.meshgrid(ax_y, ax_x, indexing="ij")
    return np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=-1)


def marker_weights(vertices: np.ndarray, faces: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns, for each point, the triangle of ``faces`` that holds it and the weights that reconstruct it [-].

    A marker is a weight on a triangle rather than a point, which is what makes it follow the gel: this is the
    assignment that turns a fabricated dot grid into the two arrays an asset stores.

    Args:
        vertices: ``(n, 3)`` body vertex positions [m].
        faces: ``(f, 3)`` body vertex indices [-]: the triangles to search, which for a pad is its coat.
        points: ``(k, 3)`` positions on those triangles [m].

    Returns:
        ``(faces_of, weights)``: ``(k, 3)`` int32 body vertex indices [-], the same triangle for every point that
        shares one, and ``(k, 3)`` float64 weights summing to one along the last axis, in the order of that triangle's
        own three vertices.

    Raises:
        ValueError: If a point is not on any triangle, or is on one whose own normal it does not lie along — a dot off
            the surface would be reconstructed somewhere else.
    """
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    triangles = vertices[faces]
    a = triangles[:, 0]
    edge0 = triangles[:, 1] - a
    edge1 = triangles[:, 2] - a
    offset = points[:, None, :] - a[None, :, :]
    d00 = np.einsum("fd,fd->f", edge0, edge0)
    d01 = np.einsum("fd,fd->f", edge0, edge1)
    d11 = np.einsum("fd,fd->f", edge1, edge1)
    d20 = np.einsum("kfd,fd->kf", offset, edge0)
    d21 = np.einsum("kfd,fd->kf", offset, edge1)
    denominator = d00 * d11 - d01 * d01
    scaled = np.where(denominator > 0.0, denominator, np.nan)
    second = (d11 * d20 - d01 * d21) / scaled
    third = (d00 * d21 - d01 * d20) / scaled
    first = 1.0 - second - third
    inside = (first >= -1e-9) & (second >= -1e-9) & (third >= -1e-9)
    if not np.all(inside.any(axis=1)):
        missing = int(np.flatnonzero(~inside.any(axis=1)).size)
        raise ValueError(
            f"{missing} of {points.shape[0]} markers are on none of the {faces.shape[0]} triangles they were searched "
            f"for; a dot that is not on the surface has no barycentric weights and would be reconstructed elsewhere"
        )
    # The containing triangle rather than the first the search meets: a dot on a shared edge is inside two of them, and
    # the one it is furthest inside is the one whose weights are least sensitive to that rounding.
    best = np.argmax(np.where(inside, np.minimum(np.minimum(first, second), third), -np.inf), axis=1)
    rows = np.arange(points.shape[0])
    weights = np.stack([first[rows, best], second[rows, best], third[rows, best]], axis=-1)
    weights = np.clip(weights, 0.0, None)
    weights /= weights.sum(axis=-1, keepdims=True)
    chosen = faces[best]
    reached = np.einsum("kv,kvd->kd", weights, triangles[best])
    error = np.linalg.norm(reached - points, axis=-1).max()
    if error > 1e-9:
        raise ValueError(
            f"a marker reconstructs {error * 1e6:.3f} um from where it was fabricated; markers are weights on the "
            f"triangles they sit on, and a dot off the surface is a dot somewhere else"
        )
    return chosen.astype(np.int32), weights


def lattice_pad(name: str = "franka_pad_lattice", spec: LatticeSpec | None = None, *, source: str = "") -> PadRig:
    """Builds a pad as a regular lattice: the body, its two masks and its dots, from the spec's own numbers.

    **Why a gel wants a lattice and not a mesher's output.** Taccel's own Franka pad is 232 tets over a
    40 x 40 x 5.9253 mm slab whose median tet edge is **7.7269 mm** — coarser than the pad is thick, with three node
    planes through it and cells up to **4x** longer in one direction than another. A pad that coarse cannot show a
    contact: the measured press of a flat 16 mm indenter pushed 2 mm into it is **0.0465 mm**, i.e. the *contact spring*
    carries the push and the elastomer is a rigid body at that resolution (`tools/diag_tactile.py`). This is the same
    pad at the resolution a soft body needs: **14 x 14 x 2** cells of **2.8571 mm**, cubic to 4.00 % in every direction,
    675 particles and 1,960 tets — and the coat a renderer rays at goes from 59 triangles to 392.

    **And how fine is fine enough is a measurement rather than a preference.** The coat is the surface a contact happens
    on, and a lattice's own resolution lever is the count across it; what a count buys is a *shape* the solver can
    resolve, and what it costs is paid twice — once in particles and once in the number of VBD sweeps the elasticity
    needs to converge. Measured on one pad with its glued face pinned, the tet damping at **1 Pa s** where the window is
    the elastic fixed point (:data:`deps.newton_pad.VBD_ITERATIONS`) and **10.5 N** pushed sideways through the coat — six
    times the **1.6-1.7 N** the shipped grasp asks, and measured to be the same compliance per newton at both, which is
    what makes the load an instrument setting (`tests/hardware/test_gel_shear.py`) — the coat's own shear is converged at **20
    iterations** on this body and at **60** on the 27-cell one, and at ten iterations the 27-cell body is **9.5x softer
    than the material it states** — **1.1138 mm** against a converged **0.1178 mm** — where this one is within a factor
    **1.6** (**0.1974 mm** against **0.1201 mm**). A body whose elasticity has not converged is not a softer gel, it is a
    *different* one (:data:`hardware.sensors.gel.GEL_YOUNG`).

    **And it is still the pad.** Every size is Taccel's: the 40 mm contact face, the 5.9253 mm thickness, the 2.9713 mm
    shoulder and the 33.9134 mm mounting face. The stem's own walls converge from the shoulder to the mounting face, so
    the body is the same shape and the mask that glues it is the same half of it; what changes is only how many pieces
    it is cut into. Measured on the shipped pad, its tets fill **92.7782 %** of the box the pad's sizes state — a
    tapered dovetail leaves exactly that much — and this lattice fills **92.7987 %** of it, i.e. the same shape to two
    hundredths of a percent.

    Args:
        name: The pad's own name [-], which is also the asset's file stem.
        spec: The pad's numbers, or ``None`` for :class:`LatticeSpec`'s own.
        source: Where the asset came from [-], for a reader.

    Returns:
        The rig, validated by :class:`PadRig` like any other: a lattice whose tets were wrong would show up as a mask or
        a marker that is not on the body rather than as a solver that says nothing.
    """
    spec = spec if spec is not None else LatticeSpec()
    vertices, layer = lattice_vertices(spec)
    tets = lattice_tets(spec.cells, int(sum(spec.layers)), cells_y=spec.cells_y, split=spec.split)
    coat = layer == 0
    stick = layer >= int(spec.layers[0])
    faces = boundary_faces(tets)
    coated = faces[np.all(coat[faces], axis=1)]
    dots = marker_grid(
        spec.marker_side,
        spec.marker_half_extent,
        rows=spec.marker_rows,
        half_extent_y=spec.marker_half_extent_y,
    )
    marker_faces, barycentric = marker_weights(vertices, coated, dots)
    volumes = (
        np.abs(
            np.einsum(
                "ij,ij->i",
                np.cross(vertices[tets[:, 1]] - vertices[tets[:, 0]], vertices[tets[:, 2]] - vertices[tets[:, 0]]),
                vertices[tets[:, 3]] - vertices[tets[:, 0]],
            )
        )
        / 6.0
    )
    return PadRig(
        name=name,
        source=source,
        mesh=PadMesh(vertices=vertices, tets=tets),
        fabrication=PadFabrication(
            stick=stick,
            coat=coat,
            marker_faces=marker_faces,
            marker_barycentric=barycentric,
            max_volume=float(volumes.max()),
            target_volume=None,
        ),
    )
