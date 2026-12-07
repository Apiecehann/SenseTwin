"""The ray cast at a pad's coat, and the geometry it reads: the state, the plane and the normal.

This is the half of :mod:`sensetwin.sensors.vbts` that decides what a frame's pixels read:
:func:`raycast_depth_kernel` casts the grid and blends the coat's own normal across the triangle it hit,
:class:`PadState` is what a cast is handed, :func:`vertex_normals` is the normal it blends, and
:func:`depth_to_normal` is the plane's own reading beside it. The renderer that launches the kernel and owns the
device buffers is :mod:`sensetwin.sensors.vbts_render`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import warp as wp

from sensetwin.sensors.tactile.pad import PadRig


RAY_MAX_DISTANCE: float = 0.03
"""How far along its own axis one ray is cast [m], and what a ray that hits nothing reports [-]: Taccel's own bound,
kept rather than derived.

It is *not* the sensor's range: a ray reports the drop it made and the grid clips that to its own ``depth_clip``, so the
10 mm start and the 3 mm clip put the deepest readable state at 13 mm, well inside this. What the bound decides is what
a ray that hits nothing reads as — and it decides it twice, because the sentinel is compared against a *drop* like a
hit is: 30 mm of travel drops less than that at a wide field of view, so the invariant this number carries is
``RAY_MAX_DISTANCE > ray_start_level + depth_clip``, which is a test and not a comment
(``tests/hardware/test_vbts_cast.py``).
"""


@wp.kernel
def raycast_depth_kernel(
    mesh: wp.uint64,
    origins_local: wp.array(dtype=wp.vec3),
    directions_local: wp.array(dtype=wp.vec3),
    rotation: wp.array(dtype=wp.mat33),
    translation: wp.array(dtype=wp.vec3),
    triangles: wp.array(dtype=wp.int32),
    vertex_normals: wp.array(dtype=wp.vec3),
    hit: wp.array(dtype=wp.float32),
    normals: wp.array(dtype=wp.vec3),
) -> None:
    """Writes each ray's **drop** [m] along the pad's own ``-z`` and the **normal** [-] where it landed.

    Two answers because a hit is two things: how deep the coat is there, which is the sensor's signal, and which way the
    surface faces, which is what the colour network reads. One thread per pixel, and the flat index is the pixel's own
    row-major index — the same order :meth:`sensetwin.sensors.pad.PadGrid.pixel_axes` states, so a ``(height, width)``
    buffer and this launch index agree without either being told about the other.

    **The normal is blended across the triangle, and that is the whole point of taking it here.** A triangle is flat, so
    its own normal is one value over its whole area and a picture drawn from it is a mosaic with one colour per facet —
    on the shipped 59-triangle coat, facets whose median edge is 7.967 mm across a 31.671 mm picture
    (``docs/sensors_and_calibration.md``). The mesh approximates a smooth elastomer, so the surface's normal is the one that
    matters, and :func:`vertex_normals` gives it at the coat's vertices; here the three are blended by the hit's own
    barycentric coordinates. Warp's are **not** the textbook ``(1 - u - v, u, v)``: ``u`` weights the triangle's *first*
    vertex, ``v`` its second and ``1 - u - v`` its third. The method is repeatable on any triangle: aim a ray at a
    point whose weights on that triangle's vertices *in order* are ``(a, b, 1 - a - b)``, and the query returns
    ``u = a``, ``v = b`` — five rays, on warp 1.17.0. Reading them the textbook way leaves the field discontinuous at
    every shared edge, which is the artifact this exists to remove rather than a detail of it, and
    `tests/hardware/test_vbts.py` is the committed case that measures the smoothness the right reading buys.

    A ray that hits nothing reports :data:`RAY_MAX_DISTANCE` as its drop *and* the rest normal, for the same reason: a
    miss is a pad at rest, and the rest state of a coat the camera faces is ``(0, 0, 1)`` in the pad's own frame.

    **A hit is a distance and an indentation is a drop**, and the two are the same number only for a ray that runs along
    the axis. The grid's rays fan out from a lens (:meth:`sensetwin.sensors.pad.PadGrid.rays`), so the drop is
    ``-distance * dir_z`` and it is taken here, on the one value the cast already has. The miss sentinel stays a *drop*
    for exactly the reason it exists: :data:`RAY_MAX_DISTANCE` is longer than ``ray_start_level + depth_clip``, so a ray
    that hits nothing reads as a pad at rest rather than as the deepest thing the grid can report — which a *distance*
    sentinel would not survive at a wide field of view, where 30 mm of travel drops only a few.

    **The ray grid arrives in the pad's own frame and the transform is applied here.** A grid is asset state that does
    not change, so it is uploaded once; a pose is what changes per step, and turning 160,000 rays on the host costs
    **6.87 ms** per frame (measured, a float64 ``(160000, 3) @ (3, 3)`` with two narrowing copies) against **0.05 ms**
    for the same multiply in this kernel. That is the difference between a pad costing what a camera costs and costing
    ten of them, and it is why the rotation and the translation are arrays of one element rather than kernel arguments:
    a warp kernel takes scalars by value, so a pose travels to the device as a buffer either way.
    """
    tid = wp.tid()
    start = rotation[0] * origins_local[tid] + translation[0]
    direction = rotation[0] * directions_local[tid]
    distance = float(0.0)
    bary_u = float(0.0)
    bary_v = float(0.0)
    sign = float(0.0)
    normal = wp.vec3()
    face = int(0)
    found = wp.mesh_query_ray(
        mesh,
        start,
        direction,
        RAY_MAX_DISTANCE,
        distance,
        bary_u,
        bary_v,
        sign,
        normal,
        face,
    )
    if found:
        hit[tid] = -distance * directions_local[tid][2]
        blended = (
            bary_u * vertex_normals[triangles[face * 3 + 0]]
            + bary_v * vertex_normals[triangles[face * 3 + 1]]
            + (1.0 - bary_u - bary_v) * vertex_normals[triangles[face * 3 + 2]]
        )
        normals[tid] = wp.normalize(blended)
    else:
        hit[tid] = RAY_MAX_DISTANCE
        normals[tid] = wp.vec3(0.0, 0.0, 1.0)


@dataclass(frozen=True, slots=True)
class PadState:
    """One pad at one step: where it stands, and where its elastomer's vertices are.

    The one thing the physics hands the renderer, and the one thing a recording of a pad has to hold: a pose is
    recoverable from forward kinematics, but a gel's shape is not a function of the finger's pose, so these vertices are
    the physics' own output.

    Attributes:
        pad_frame: ``(4, 4)`` float64 transform from the pad's own frame to the world [-]: ``z = 0`` is the contact
            face and ``+z`` runs into the finger, which is the frame the ray grid is stated in.
        vertices: ``(n, 3)`` float32 body vertex positions in **world** coordinates [m], one per vertex of the rig's
            body and in its order.
    """

    pad_frame: np.ndarray
    vertices: np.ndarray

    def __post_init__(self) -> None:
        """Refuses a state whose pose is not a transform or whose vertices are not a body."""
        if np.shape(self.pad_frame) != (4, 4):
            raise ValueError(f"a pad's frame is a 4x4 transform, not {np.shape(self.pad_frame)}")
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError(f"a pad state's vertices are (n, 3) [m], not {self.vertices.shape}")

    @classmethod
    def at_rest(cls, rig: PadRig, pad_frame: np.ndarray | None = None) -> "PadState":
        """Returns the pad undeformed, at its own frame or at the pose given.

        Args:
            rig: The pad, whose own vertices are the rest state.
            pad_frame: Where the pad stands, or ``None`` for the identity — a pad at its own origin, which is the state
                a renderer is checked against.

        Returns:
            The state.
        """
        frame = np.eye(4) if pad_frame is None else np.asarray(pad_frame, dtype=np.float64)
        vertices = rig.rest_vertices().astype(np.float64) @ frame[:3, :3].T + frame[:3, 3]
        return cls(pad_frame=frame, vertices=vertices.astype(np.float32))


def vertex_normals(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Returns the normal at each vertex of a coat mesh [-], which is what makes a coarse coat photograph smoothly.

    ``points`` is ``(v, 3)`` in the pad's own frame [m] and ``triangles`` names three of them per face; the answer is
    ``(v, 3)`` unit vectors in that same frame, one per point. Each face's own normal is ``(-dz/dx, -dz/dy, 1)`` up to
    its winding, and a vertex takes the **area-weighted** mean of the faces that name it — the cross products are left
    unnormalised, so a larger face counts for more, which is what makes the blended field follow the surface rather than
    the triangulation.

    **The winding is not trusted.** ``sensetwin.sensors.pad.boundary_faces`` states each face in the winding of the *tet
    that owns it*, and neighbouring tets do not agree — on the shipped coat's 59 faces, 28 wind one way and 31 the other
    — so a straight sum cancels: it reaches **3.6e-12 m^2** at the worst vertex where a single face normal is **9.3e-6**,
    and normalising that divides by nothing. Every face is therefore flipped to the side the camera is on — ``+z``, which
    is the side of an open contact face that any ray from the lens meets — before it is accumulated, and that is a
    statement about the sensor rather than a repair of the file. A vertex no face names keeps ``(0, 0, 1)``.

    Args:
        points: ``(v, 3)`` the coat's own vertices [m], in the pad's frame.
        triangles: ``(f, 3)`` int indices into ``points`` [-].

    Returns:
        ``(v, 3)`` float32 unit normals [-].
    """
    corners = np.asarray(points, dtype=np.float64)[np.asarray(triangles, dtype=np.int64)]
    faces = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    faces[faces[:, 2] < 0.0] *= -1.0
    accumulated = np.zeros(np.shape(points), dtype=np.float64)
    for corner in range(3):
        np.add.at(accumulated, np.asarray(triangles, dtype=np.int64)[:, corner], faces)
    length = np.linalg.norm(accumulated, axis=1, keepdims=True)
    fine = length[:, 0] > 0.0
    accumulated[fine] /= length[fine]
    accumulated[~fine] = (0.0, 0.0, 1.0)
    return accumulated.astype(np.float32)


def depth_to_normal(depth: torch.Tensor, pixel_size: float) -> torch.Tensor:
    """Returns the normal a depth plane implies, per pixel, from the plane [m] and the pixel's side on the gel [m/px].

    ``depth`` is ``(..., height, width)`` [m] and the answer is ``(..., height, width, 3)`` [-]: ``(-dz/dx, -dz/dy, 1)``
    normalised, so a flat plane is ``(0, 0, 1)``.

    **This is the plane's reading and not the picture's input.** A picture is drawn from the coat's own normals
    (:func:`vertex_normals`), which are smooth across the mesh; a normal read off the plane is constant over each flat
    triangle and jumps at its edges, which is a property of the discretisation — the reason the two differ is measured,
    and :mod:`tools.diag_tactile` reports them side by side. What this function is still for is a caller that has a
    *plane* and no mesh: the depth plane is the sensor's recorded signal (``sensetwin.sensors.tactile``), and Taccel's own
    renderer derives its normal this way.

    **The differences are divided by the pixel's side, so what comes back is a slope.** ``torch.gradient`` differentiates
    against the *pixel index*, which leaves its answer scaled by ``pixel_size`` — ``dz`` per pixel and not ``dz`` per
    metre — and on this pad a 1 mm half-press is a tilt of **1.48e-5** that way and **0.186** as a slope, four orders of
    magnitude apart (`tests/hardware/test_vbts.py`). The two are the same four lines of arithmetic and only one of them
    is a tilt a network can read: handed ``dz`` per pixel Taccel's own weights answer **the same frame for every press**
    — 36.71 of 255 at most for a 0.0, a 0.2 and a 2.0 mm press alike — and handed the slope they answer a picture that
    grows with the press and peaks on the **rim** of a contact (`tests/hardware/test_vbts.py`). That is why the grid's
    ``pixel_size`` reaches this function at all, and it is a departure from the port that Taccel's own renderer takes the
    other way.

    Args:
        depth: The depth plane [m].
        pixel_size: How much of the pad one pixel covers [m/px], from the grid that cast the plane
            (:attr:`sensetwin.sensors.pad.PadGrid.pixel_size`).

    Returns:
        The normal per pixel [-].
    """
    d_dy = torch.gradient(depth, dim=-2)[0] / pixel_size
    d_dx = torch.gradient(depth, dim=-1)[0] / pixel_size
    normals = torch.stack((-d_dx, -d_dy, torch.ones_like(depth)), dim=-1)
    return normals / torch.linalg.vector_norm(normals, dim=-1, keepdim=True)
