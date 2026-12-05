"""The pad as a soft body: the mesh, the masks, the markers, and the grid that says how it is photographed.

These are the pad tier's data classes and the derived sets over them — the coat's own topology and the markers'
barycentric positions — which is the half of the asset a solver and a renderer are handed and never record.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sensetwin.sensors.tactile.pad_topology import boundary_faces


@dataclass(frozen=True, slots=True)
class PadMesh:
    """A pad's body: a tetrahedral mesh in the pad's own frame [-].

    Attributes:
        vertices: ``(n, 3)`` float64 vertex positions [m]. Float64 rather than float32 because the asset is the
            reference a renderer is compared against and a cast is a reader's decision, not a file's.
        tets: ``(m, 4)`` int32 tet vertex indices [-].
    """

    vertices: np.ndarray
    tets: np.ndarray

    def __post_init__(self) -> None:
        """Refuses a mesh whose tets name a vertex it does not have, which is the one way a mask can go wrong."""
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError(f"a pad's vertices are (n, 3) [m], not {self.vertices.shape}")
        if self.tets.ndim != 2 or self.tets.shape[1] != 4:
            raise ValueError(f"a pad's tets are (m, 4) vertex indices, not {self.tets.shape}")
        if self.tets.size and (self.tets.min() < 0 or self.tets.max() >= self.vertices.shape[0]):
            raise ValueError(
                f"a pad's tets name vertices 0..{self.vertices.shape[0] - 1}, and this mesh names "
                f"{self.tets.min()}..{self.tets.max()}; a tet index outside the vertex array is a mask applied in "
                f"another index space"
            )

    @property
    def n_vertices(self) -> int:
        """The number of vertices [-]."""
        return int(self.vertices.shape[0])

    @property
    def n_tets(self) -> int:
        """The number of tets [-]."""
        return int(self.tets.shape[0])

    @property
    def thickness(self) -> float:
        """The pad's thickness [m]: the span of its own ``z``, from the contact face to the mounting face."""
        return float(self.vertices[:, 2].max() - self.vertices[:, 2].min())


@dataclass(frozen=True, slots=True)
class PadFabrication:
    """What the fabricator decided about a pad's vertices: which are glued, which are coated, and where the dots are.

    Attributes:
        stick: ``(n,)`` bool over the body's vertices: the ones glued to the finger, which is the mounting face.
        coat: ``(n,)`` bool over the body's vertices: the ones the camera sees, which is the contact face.
        marker_faces: ``(k, 3)`` int32 body vertex indices [-]: the triangle each marker's dot sits on.
        marker_barycentric: ``(k, 3)`` float64 weights that sum to one along the last axis [-], in the order Taccel's
            fabricator writes them (``w, v, u``), which is what reconstructs a marker from a triangle's three positions.
        max_volume: The largest tet's volume the mesher actually produced [m^3].
        target_volume: The ``max_volume`` the mesher was asked for [m^3], or ``None`` when the file did not state one.
    """

    stick: np.ndarray
    coat: np.ndarray
    marker_faces: np.ndarray
    marker_barycentric: np.ndarray
    max_volume: float | None = None
    target_volume: float | None = None

    @property
    def n_markers(self) -> int:
        """The number of markers [-]."""
        return int(self.marker_faces.shape[0])


@dataclass(frozen=True, slots=True)
class PadGrid:
    """How a pad is photographed: the pixel grid, the pixel's size on the elastomer, and where the rays start.

    The pad tier's analogue of a camera's lens and mount — a statement about a *sensor*, not about an asset — and the
    reason two sensors can share one pad.

    Attributes:
        width: Image width [px], across the pad's ``x``.
        height: Image height [px], down the pad's ``y``.
        pixel_size: A pixel's side on the elastomer [m/px]. The shipped pad is 40 mm square and Taccel's field of view
            is ``0.079375 mm`` over 400 px, so the picture covers the pad's central **31.75 mm** and not the whole pad.
        ray_start_level: Where a ray crosses the pad's own ``+z`` [m], above the contact face. Taccel's own 10 mm.
        depth_clip: The largest indentation the sensor reports [m]. A deeper deformation is clipped to this, which is
            what keeps a squeezed pad from reporting a depth its own calibration never saw.
        camera_level: How far the sensor's optical centre stands above the contact face [m]. The rays are a **camera's**
            and not a raster's (see :meth:`rays`), so this is the one field that decides what a deformation does to the
            picture; a value at or below :attr:`ray_start_level` is refused.
    """

    width: int = 400
    height: int = 400
    pixel_size: float = 7.9375e-05
    ray_start_level: float = 0.01
    depth_clip: float = 3e-3
    camera_level: float = 0.0275

    def __post_init__(self) -> None:
        """Refuses a grid with no pixels, a non-positive scale, or a camera the rays cannot start in front of."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"a pad's grid is a positive width x height, not {self.width} x {self.height}")
        if self.pixel_size <= 0.0 or self.ray_start_level <= 0.0 or self.depth_clip <= 0.0:
            raise ValueError(
                f"a pad's pixel size [m/px], ray start level [m] and depth clip [m] are all positive, and this grid "
                f"states {self.pixel_size}, {self.ray_start_level} and {self.depth_clip}"
            )
        if self.camera_level <= self.ray_start_level:
            raise ValueError(
                f"a pad's camera stands {self.camera_level} m above the contact face and its rays cross "
                f"{self.ray_start_level} m, and a ray has to start between the lens and the face it is cast at"
            )

    @property
    def n_pixels(self) -> int:
        """The number of pixels the grid samples [-]."""
        return int(self.width * self.height)

    @property
    def extent(self) -> tuple[float, float]:
        """The grid's own side lengths on the elastomer [m], ``(x, y)``, spanning pixel centres."""
        return ((self.width - 1) * self.pixel_size, (self.height - 1) * self.pixel_size)

    def pixel_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns each pixel's ``(x, y)`` in the pad's frame [m], as two ``(n_pixels,)`` arrays in row-major order.

        **The one statement of the pixel convention.** Pixel ``(row h, column w)`` is at ``x = (w - (W - 1) / 2) *
        pixel_size`` and ``y = (h - (H - 1) / 2) * pixel_size``: columns run along ``x``, rows along ``y``, both centred
        on the grid's midpoint. The flat index is ``h * width + w``, which is what a warp kernel launched over
        ``n_pixels`` and a ``(height, width)`` buffer both agree on without being told.

        Returns:
            ``(x, y)``, each ``(n_pixels,)`` float32 [m].
        """
        rows, columns = np.meshgrid(
            np.arange(self.height, dtype=np.float64),
            np.arange(self.width, dtype=np.float64),
            indexing="ij",
        )
        x = (columns.ravel() - (self.width - 1) / 2.0) * self.pixel_size
        y = (rows.ravel() - (self.height - 1) / 2.0) * self.pixel_size
        return x.astype(np.float32), y.astype(np.float32)

    def pixel_of(self, points: np.ndarray) -> np.ndarray:
        """Returns the ``(column, row)`` a set of points in the pad's own frame lands on: the inverse of
        :meth:`pixel_axes`.

        **The same convention read backwards, and through the same camera the rays go through.** A point at ``z = 0``
        lands where :meth:`pixel_axes` puts it; a point standing ``z`` above the contact face is seen *outward* from
        where it is, by the lens's own parallax — ``(x, y) * camera_level / (camera_level - z)``. That factor is the
        whole reason a tactile picture is a picture: a marker pressed toward the lens moves in the image even when it
        has not moved across the pad at all, which an orthographic projection cannot show. Measured on this tier's own
        cycle, the furthest marker of the pair moves **0.280-0.303 mm** at the press — **0.45-0.48 of a pixel** on the
        recording's own **0.625 mm/px** grid — so the component a parallel grid draws as nothing is nearly half a
        pixel of the picture (`tests/integration/test_tactile_pad.py`).

        A point outside the grid comes back outside it rather than clipped: off-grid is what a caller has to be able to
        *see*, because a grid whose field of view does not reach the pad's markers is a grid that cannot show them.

        Args:
            points: ``(n, 2)`` or ``(n, 3)`` positions in the pad's frame [m]; only ``x`` and ``y`` place the pixel,
                and ``z`` is what the camera divides by.

        Returns:
            ``(n, 2)`` float64 ``(column, row)`` pixel coordinates [-] — fractional, since a marker is not on a pixel
            centre.

        Raises:
            ValueError: If the points are not ``(n, 2)`` or ``(n, 3)``, or one of them stands at or behind the camera,
                where no pixel sees it.
        """
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] < 2:
            raise ValueError(f"a pad's points are (n, 2) or (n, 3) [m], not {points.shape}")
        depth = np.zeros(len(points)) if points.shape[1] < 3 else points[:, 2]
        if np.any(depth >= self.camera_level):
            raise ValueError(
                f"a pad's camera stands {self.camera_level} m above the contact face and a point at "
                f"{float(depth.max())} m is at or behind it, where no pixel sees it"
            )
        seen = self.camera_level / (self.camera_level - depth)
        columns = points[:, 0] * seen / self.pixel_size + (self.width - 1) / 2.0
        rows = points[:, 1] * seen / self.pixel_size + (self.height - 1) / 2.0
        return np.stack([columns, rows], axis=-1)

    def pixel_coordinates(self) -> np.ndarray:
        """Returns each pixel's own ``(x, y)`` in **pixel units**, for the renderer's positional encoding.

        Not the same statement as :meth:`pixel_axes`, and deliberately: Taccel's network is trained on the *index* of a
        pixel divided by the image's size, so the encoding is a function of the grid and not of the pixel's physical
        size. Feeding it metres would be a plausible error with a picture-shaped symptom.

        Returns:
            ``(n_pixels, 2)`` float32 pixel coordinates [-].
        """
        rows, columns = np.meshgrid(
            np.arange(self.height, dtype=np.float64),
            np.arange(self.width, dtype=np.float64),
            indexing="ij",
        )
        return np.stack([columns.ravel(), rows.ravel()], axis=-1).astype(np.float32)

    def rays(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns the ray grid in the pad's frame [m]: one origin and one direction per pixel.

        **The rays are one camera's, and that is what makes a pad's picture a picture rather than a height map.** Each
        one leaves the optical centre at :attr:`camera_level` on the pad's ``+z`` and passes through the ``(x, y)``
        :meth:`pixel_axes` gives its pixel on the **contact face**, so the footprint at rest is exactly the grid's
        field of view and a deformed surface is seen through a lens: a point that rises is met by a ray whose lateral
        position has moved, which is the parallax :meth:`pixel_of` reads back. An orthographic grid — every ray along
        ``-z`` — is the same footprint and a different sensor, and it is the one thing a *marker* cannot be drawn on.

        The direction is a unit vector, and its ``z`` is negative: a hit is a distance **along the ray** while an
        indentation is a drop **along the pad's own ``-z``**, and the two differ by that component. So the origins do
        not lie on a plane — they are where each ray crosses ``z = ray_start_level``, which is where the cast still
        begins — and :meth:`sensetwin.sensors.vbts.VbtsRenderer.depth` is what turns the one into the other. At rest
        every ray drops exactly ``ray_start_level`` and the plane reads zero, whatever the camera is.

        Returns:
            ``(origins, directions)``, each ``(n_pixels, 3)`` float32 [m] and [-].
        """
        x, y = (axis.astype(np.float64) for axis in self.pixel_axes())
        level = float(self.ray_start_level)
        # Where a ray at this pixel crosses `z = ray_start_level`, on its way from the camera to `(x, y, 0)`.
        crossed = (self.camera_level - level) / self.camera_level
        origins = np.stack([x * crossed, y * crossed, np.full_like(x, level)], axis=-1)
        directions = np.stack([x, y, np.full_like(x, -self.camera_level)], axis=-1)
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        return origins.astype(np.float32), directions.astype(np.float32)


@dataclass(frozen=True, slots=True)
class PadRig:
    """One pad, ready to be simulated and photographed: a body, what is glued and coated, and a grid.

    The static half of the split this tier is built on: a rig is asset state, loaded once, handed to the solver and to
    the renderer, and never recorded. What changes every step is the *state* of its vertices, which is the solver's
    output and the only thing a renderer reads (:mod:`sensetwin.sensors.vbts`).

    Attributes:
        name: The pad's own name [-], which is also the asset's file stem.
        mesh: The body.
        fabrication: The masks and markers, all in the body's index space.
        grid: How it is photographed.
        source: Where the asset came from [-], for a reader; an empty string when the file did not say.
    """

    mesh: PadMesh
    fabrication: PadFabrication
    grid: PadGrid = PadGrid()
    name: str = "pad"
    source: str = ""

    def __post_init__(self) -> None:
        """Refuses a rig whose masks do not cover its body, which is a mask from another index space."""
        n = self.mesh.n_vertices
        for field, mask in (("stick", self.fabrication.stick), ("coat", self.fabrication.coat)):
            if np.shape(mask) != (n,):
                raise ValueError(
                    f"a pad's {field} mask is one entry per body vertex ({n}), and this one has shape "
                    f"{np.shape(mask)}; Taccel writes a coat mask in the body's index space and a second one in the "
                    f"surface mesh's, and they are not the same array"
                )
        if self.fabrication.marker_faces.size and (
            self.fabrication.marker_faces.min() < 0 or self.fabrication.marker_faces.max() >= n
        ):
            raise ValueError(
                f"a pad's markers sit on body triangles 0..{n - 1}, and this pair names "
                f"{self.fabrication.marker_faces.min()}..{self.fabrication.marker_faces.max()}"
            )

    @property
    def coat_faces(self) -> np.ndarray:
        """The coat's triangles ``(f, 3)`` [-]: the boundary triangles all of whose vertices are coated.

        Computed rather than stored, because it is the one derived set in the asset and deriving it means a file cannot
        disagree with itself. The coat is an **open** region — it is the contact face of a closed body — so this is a
        disc and not a shell, which is what the renderer wants: a ray from the mounting side must pass through the
        absent mounting face and hit the coat.
        """
        coated = self.fabrication.coat
        boundary = boundary_faces(self.mesh.tets)
        return boundary[np.all(coated[boundary], axis=1)]

    def coat_surface(self, vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns the coat as a mesh of its own — ``(points, triangles)`` — for a ray tracer to be given.

        The coat's triangles name a subset of the body's vertices, and a ``wp.Mesh`` wants its own dense array: this is
        the gather that turns one into the other, and the only place the *coat's* index space differs from the body's.
        A caller that draws the same rig every step keeps :meth:`coat_topology`'s two arrays instead of calling this,
        because the topology is asset state and the gather is the only per-step work.

        Args:
            vertices: ``(n, 3)`` body vertex positions [m], in whichever frame the caller is casting in.

        Returns:
            ``(points, triangles)``: ``(c, 3)`` float32 positions [m] and ``(f, 3)`` int32 indices into them [-].
        """
        used, triangles = self.coat_topology()
        return np.asarray(vertices, dtype=np.float32)[used], triangles

    def coat_topology(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns the coat's own topology — ``(used, triangles)`` — which is a function of the asset alone.

        ``used`` is the body vertex indices the coat's triangles name, in the body's order, and ``triangles`` indexes
        *that* array. Both are asset state: a renderer computes them once and per step gathers only the points.

        Returns:
            ``(used, triangles)``: ``(c,)`` int64 body vertex indices [-], and ``(f, 3)`` int32 indices into them.
        """
        return coat_topology(self.mesh.tets, self.fabrication.coat)

    def marker_points(self, vertices: np.ndarray) -> np.ndarray:
        """Returns the markers' positions [m] for a deformed body, each a weighted sum of its triangle's vertices.

        Args:
            vertices: ``(n, 3)`` body vertex positions [m].

        Returns:
            ``(k, 3)`` marker positions [m].
        """
        return marker_points(np.asarray(vertices), self.fabrication.marker_faces, self.fabrication.marker_barycentric)

    def rest_vertices(self) -> np.ndarray:
        """Returns the body at rest, float32, which is what a solver's initial state and a renderer both start from."""
        return self.mesh.vertices.astype(np.float32)

    def contact_spacing(self) -> float:
        """Returns how far apart the coat's own vertices are [m] — the pad's resolution *where a contact happens*.

        **The number a particle-against-shape penalty has to be stated against.** Newton's soft contact is a spring per
        particle, so one per-particle stiffness on a finer coat is a *stiffer surface*, by the ratio of the squares of
        the two spacings — measured, the same ``soft_contact_ke`` on the shipped lattice reads a **0.1692 mm** press
        where Taccel's own mesh reads **0.0465 mm**, and the press forces it puts on a rigid body go from tens of
        newtons to the thousands (`sensetwin.sensors.gel.GEL_CONTACT_PRESSURE`).

        The **coat's** vertices rather than the body's, because the coat is the surface a shape touches: the two agree on
        a lattice and do not on a mesh whose glued half is coarser than its contact face. The spacing is the mean
        nearest-neighbour distance, not a count over an area: a pad's coat is a square of its own side and a mesh may
        sample it unevenly, which a count would hide.

        Returns:
            The mean nearest-neighbour distance among the coated vertices [m].
        """
        points = np.asarray(self.mesh.vertices, dtype=np.float64)[self.fabrication.coat]
        gaps = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
        np.fill_diagonal(gaps, np.inf)
        return float(gaps.min(axis=1).mean())

    def stated(self) -> dict[str, Any]:
        """Returns the asset as the JSON body a file holds, without the format's own name."""
        return {
            "name": self.name,
            "source": self.source,
            "max_volume_m3": self.fabrication.max_volume,
            "target_volume_m3": self.fabrication.target_volume,
            "vertices": self.mesh.vertices.tolist(),
            "tets": self.mesh.tets.tolist(),
            "stick_mask": self.fabrication.stick.astype(np.int8).tolist(),
            "coat_mask": self.fabrication.coat.astype(np.int8).tolist(),
            "marker_faces": self.fabrication.marker_faces.tolist(),
            "marker_barycentric": self.fabrication.marker_barycentric.tolist(),
        }


def coat_topology(tets: np.ndarray, coat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the coat's own topology — ``(used, triangles)`` — from a body's tets and its coat mask.

    Split out of :meth:`PadRig.coat_surface` because a solver has the *arrays* and not a rig, and because a renderer
    wants the two index arrays once rather than a gather per step.

    Args:
        tets: ``(m, 4)`` tet vertex indices [-].
        coat: ``(n,)`` bool coat mask over the body's vertices [-].

    Returns:
        ``(used, triangles)``: ``(c,)`` int64 body vertex indices [-] in the body's own order, and ``(f, 3)`` int32
        indices into them [-].

    Raises:
        ValueError: If no boundary face of the tets has all three vertices coated, so there is nothing to photograph.
    """
    faces = boundary_faces(tets)
    faces = faces[np.all(np.asarray(coat, dtype=bool)[faces], axis=1)]
    if faces.size == 0:
        raise ValueError(
            "a pad's coat has no triangles: no boundary face of its tets has all three vertices coated, so there is "
            "nothing for a camera to see"
        )
    used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    return used, inverse.reshape(-1, 3).astype(np.int32)


def coat_surface(vertices: np.ndarray, coat: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the coat's own dense mesh — ``(points, triangles)`` — from a body and its coat mask.

    Args:
        vertices: ``(n, 3)`` body vertex positions [m].
        coat: ``(n,)`` bool coat mask over the body's vertices [-].
        tets: ``(m, 4)`` tet vertex indices [-].

    Returns:
        ``(points, triangles)``: ``(c, 3)`` float32 positions [m] and ``(f, 3)`` int32 indices into them [-]. The
        points are the coated vertices the coat's triangles use, in the order the body states them.
    """
    used, triangles = coat_topology(tets, coat)
    return np.asarray(vertices, dtype=np.float32)[used], triangles


def marker_points(vertices: np.ndarray, faces: np.ndarray, barycentric: np.ndarray) -> np.ndarray:
    """Returns marker positions [m] as a barycentric sum over each marker's triangle.

    Args:
        vertices: ``(n, 3)`` body vertex positions [m].
        faces: ``(k, 3)`` body vertex indices [-].
        barycentric: ``(k, 3)`` weights that sum to one [-].

    Returns:
        ``(k, 3)`` marker positions [m].
    """
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    weights = np.asarray(barycentric, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(vertices, dtype=np.float64)[faces]
    return np.einsum("kj,kjd->kd", weights, triangles)
