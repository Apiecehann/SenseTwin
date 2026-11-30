"""The meshes a recording draws: the robot, the object and the table, read from the task's own USDs.

A frame is joined to the scene by a prim path, and a wrong path draws a plausible object rather than raising -- the
failure ``tools/render_video.py``'s tests exist for. ``mesh_from_usd`` is that read, ``load_assets`` the join, the
hand-built meshes beside them are the shapes this project authors rather than reads, and ``load_scene`` is the stage
the tool calls for it.
"""

from __future__ import annotations

import sys

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from assets.registry import cup_rigid_usd_path, franka_usd_path
from visualization.software import Mesh

ROBOT_BODIES: tuple[str, ...] = (
    "panda_link0", "panda_link1", "panda_link2", "panda_link3", "panda_link4",
    "panda_link5", "panda_link6", "panda_link7", "panda_hand",
    "panda_leftfinger", "panda_rightfinger",
)
"""Robot bodies to draw, in the order the articulation reports them."""

COLOURS: dict[str, tuple[int, int, int]] = {
    "arm": (168, 172, 180),
    "panda_hand": (120, 126, 136),
    "panda_leftfinger": (90, 96, 106),
    "panda_rightfinger": (90, 96, 106),
    "table": (96, 86, 74),
    "cup": (232, 228, 214),
}
"""Per-part base colours [-]. The two jaws share one so a pad reads as a pad, and the palm is darker than the arm."""

TABLE_SIZE: tuple[float, float, float] = (1.20, 0.80, 0.05)
TABLE_POSITION: tuple[float, float, float] = (0.5, 0.0, -0.025)

MAX_TRIANGLES = 4000
"""Meshes above this are replaced by their bounding box [-].

The Franka's collision meshes for the arm links are convex hulls of modest size, but nothing guarantees that, and a
software rasteriser is not the place to discover otherwise. A box in the right place is honest for a link's *pose*,
which is all the arm's links are there to show.
"""


def mesh_from_usd(path: str, prim_path: str, colour: tuple[int, int, int]) -> Mesh | None:
    """Reads a prim's collision meshes as one mesh, in the prim's own frame.

    Collision meshes rather than visual meshes, deliberately: those are the shapes the physics collides, so a frame
    showing a pad touching the cup is showing the same geometry the solver resolved.

    Args:
        path: USD file to open.
        prim_path: Path of the prim inside it.
        colour: Base colour for the mesh.

    Returns:
        The combined mesh with each collider's transform applied, or ``None`` if the prim has no collision mesh.
    """
    stage = Usd.Stage.Open(path)
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return None
    cache = UsdGeom.XformCache()
    body = np.array([[float(cache.GetLocalToWorldTransform(prim)[i][j]) for j in range(4)] for i in range(4)])
    inverse = np.linalg.inv(body)
    points: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    offset = 0
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not child.HasAPI(UsdPhysics.CollisionAPI) or child.GetTypeName() != "Mesh":
            continue
        geom = UsdGeom.Mesh(child)
        vertices = np.asarray(geom.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(geom.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(geom.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if vertices.size == 0 or counts.size == 0:
            continue
        matrix = np.array([[float(cache.GetLocalToWorldTransform(child)[i][j]) for j in range(4)] for i in range(4)])
        local = vertices @ matrix[:3, :3] + matrix[3, :3]
        local = local @ inverse[:3, :3] + inverse[3, :3]
        triangles = []
        cursor = 0
        for count in counts:
            if count == 3:
                triangles.append(indices[cursor : cursor + 3])
            elif count == 4:  # a quad, split so nothing is dropped
                quad = indices[cursor : cursor + 4]
                triangles.extend([[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]])
            cursor += int(count)
        if not triangles:
            continue
        points.append(local)
        faces.append(np.asarray(triangles, dtype=np.int64) + offset)
        offset += len(local)
    if not points:
        return None
    return Mesh(np.concatenate(points), np.concatenate(faces), colour)


def box_mesh(size: tuple[float, float, float], colour: tuple[int, int, int]) -> Mesh:
    """Returns an axis-aligned box centred on the origin.

    Args:
        size: ``(x, y, z)`` extent [m].
        colour: Base colour.

    Returns:
        The box mesh, 12 triangles.
    """
    half = np.array(size, float) / 2.0
    corners = np.array([[sx * half[0], sy * half[1], sz * half[2]]
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    faces = np.array([
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
        [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ])
    return Mesh(corners, faces, colour)


def bounds_box(mesh: Mesh, colour: tuple[int, int, int]) -> Mesh:
    """Returns an axis-aligned box around a mesh's local bounds, for meshes too heavy to draw.

    Args:
        mesh: The mesh to bound.
        colour: Base colour.

    Returns:
        The box mesh.
    """
    low, high = mesh.points.min(axis=0), mesh.points.max(axis=0)
    half = (high - low) / 2.0
    return box_mesh(tuple(2.0 * half), colour)


def cylinder_mesh(
    radius: float, height: float, colour: tuple[int, int, int], segments: int = 24, base_at_origin: bool = False
) -> Mesh:
    """Returns a capped cylinder, for the proxy cup, wound **outward**.

    The proxy cup is the one object in the frame whose mesh this project authors rather than reads, so it is the one
    object that can be wound the wrong way — and it was. Every face pointed at the axis instead of away from it, which
    the renderer's back-face culling turns into a picture rather than an error: the *outer* surface is dropped and the
    far wall's *inner* surface is drawn in its place, and both caps vanish, because their normals were inverted too. The
    object is 60 mm across and 90 mm tall and it rendered as an unlit shell with no top — measured, **0 of 96 faces**
    pointed outward, and the two cap-centre vertices were not referenced by any face at all (the fan was built from a
    vertex on the rim, which happens to tile the disc but with two degenerate triangles in it).

    That is the worst kind of bug for this instrument, because the picture still looks like *an* object on a table. It is
    why the winding is now a property the tests assert on the mesh itself, rather than something a viewer is expected to
    notice: see ``tests/tools/test_render_video_panels.py``.

    Args:
        radius: Radius [m].
        height: Height [m].
        colour: Base colour.
        segments: Radial subdivisions [-].
        base_at_origin: Put the cylinder's *base* on the origin instead of centring it. The two cup modes do not share
            an origin convention, so a fallback drawn in the wrong one is not a small error: a centred cylinder placed
            at a reference cup's base-origin pose hangs its lower half below the table, which in a video reads exactly
            like a cup sunk into the table. See :func:`tasks.move_cup.assets.cup_spawn_z`.

    Returns:
        The mesh.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ring = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
    offset = height / 2.0 if base_at_origin else 0.0
    top, bottom = height / 2.0 + offset, -height / 2.0 + offset
    points = np.concatenate([
        np.concatenate([ring, np.full((segments, 1), top)], axis=1),  # 0 .. segments-1
        np.concatenate([ring, np.full((segments, 1), bottom)], axis=1),  # segments .. 2*segments-1
        [[0.0, 0.0, top], [0.0, 0.0, bottom]],  # 2*segments, 2*segments+1: the two cap centres
    ])
    top_centre, bottom_centre = 2 * segments, 2 * segments + 1
    faces = []
    for index in range(segments):
        nxt = (index + 1) % segments
        # The ring runs counter-clockwise seen from +z, so this winding puts the side normals radially outward.
        faces.append([index, segments + nxt, nxt])
        faces.append([index, segments + index, segments + nxt])
        # Caps fan from their own centre vertex: +z on the top, -z on the bottom.
        faces.append([top_centre, index, nxt])
        faces.append([bottom_centre, segments + nxt, segments + index])
    return Mesh(points, np.asarray(faces, dtype=np.int64), colour)


def load_assets(cup_mode: str, env_cfg) -> tuple[dict[str, Mesh], Mesh | None, Mesh]:
    """Loads the meshes the video needs.

    Args:
        cup_mode: One of the task config's spawn modes: a :class:`~tasks.move_cup.assets.CupSpawnMode` name — the boxes,
            the rod, the proxy cup and the benchmark's own USD cup.
        env_cfg: The environment config, for the proxy cup's dimensions.

    Returns:
        ``(robot meshes by body name, cup mesh or None, table mesh)``.
    """
    robot_path = franka_usd_path()
    robot: dict[str, Mesh] = {}
    for body in ROBOT_BODIES:
        colour = COLOURS.get(body, COLOURS["arm"])
        mesh = mesh_from_usd(robot_path, f"/panda/{body}", colour)
        if mesh is None:
            continue
        if len(mesh.faces) > MAX_TRIANGLES:
            mesh = bounds_box(mesh, colour)
        robot[body] = mesh

    cup: Mesh | None = None
    if cup_mode == "usd":
        # The **wrapper**, which is what the simulator spawns, and the prim the spawner makes the rigid-body root:
        # `/cup`. Reading the cached layer instead silently produced nothing — its default prim is `cup_yellow`, so
        # `/cup` and `/cup/geometry` are both invalid there — and `mesh_from_usd` answers a missing prim with `None`.
        # The fallback below then drew a *proxy* cylinder, centred on its origin, at a reference cup's base-origin pose,
        # which hangs 43 mm of it below the table top. That is what the recorded videos showed, and it was read as the
        # cup being stuck in the ground.
        cup = mesh_from_usd(cup_rigid_usd_path("yellow"), "/cup", COLOURS["cup"])
        if cup is None:
            print(
                f"[video] WARNING: no collision mesh under /cup in {cup_rigid_usd_path('yellow')}; "
                "falling back to a proxy cylinder, so the cup's shape in this video is NOT the spawned asset.",
                file=sys.stderr,
            )
    if cup is None:
        from tasks.move_cup.assets import (
            BOX_MODES,
            CUP_HEIGHT,
            CUP_RADIUS,
            CupSpawnMode,
            cup_box_size,
            cup_rod_size,
        )

        spawn_mode = CupSpawnMode(cup_mode)
        rod = cup_rod_size(spawn_mode)
        if spawn_mode in BOX_MODES:
            # The mode's own box at the mode's own size: a die is 25 mm, a bar 25 x 25 x 60 and the benchmark's cube 60,
            # and drawing any one for another would be a picture of an object the scene does not contain — which is
            # exactly the failure this branch already carries a warning about, one object over.
            cup = box_mesh(cup_box_size(spawn_mode), COLOURS["cup"])
        elif rod is not None:
            # **And a solid that is a cylinder at the cylinder's own size**, which is the same failure a third time: with
            # no branch here, `--cup-spawn-mode rod` fell through to the *proxy cup* below, so the frame drew a 60 mm
            # cylinder 90 mm tall where the scene spawns a 25 mm rod 60 mm tall. The jaws close with the gel's faces on
            # the spawned 12.5 mm radius, which put each finger's metal face 10.6 mm **inside the drawn object** — and a
            # viewer of that recording reported the jaws crashing into the rod, which is what the picture showed and what
            # the simulator did not. The size is resolved through the mode (`cup_rod_size`), never carried beside it, and
            # a rod's origin is its middle (`cup_origin_to_top`), so it is drawn centred.
            cup = cylinder_mesh(rod[0], rod[1], COLOURS["cup"], base_at_origin=False)
        else:
            # A fallback drawn in the mode's own origin convention, so it at least lands where the body does.
            cup = cylinder_mesh(CUP_RADIUS, CUP_HEIGHT, COLOURS["cup"], base_at_origin=spawn_mode is CupSpawnMode.USD)
    return robot, cup, box_mesh(TABLE_SIZE, COLOURS["table"])


def load_scene(cfg: object) -> tuple[dict[str, Mesh], Mesh | None, Mesh, str]:
    """Loads the objects a recording draws and reports what was read.

    Args:
        cfg: The built task config, whose ``cup_spawn_mode`` names the object.

    Returns:
        ``(robot meshes by body name, cup mesh or None, table mesh, the mode's own name)``.
    """
    mode = str(cfg.cup_spawn_mode)
    robot_meshes, cup_mesh, table_mesh = load_assets(mode, cfg)
    print(f"[video] robot meshes: {{{', '.join(f'{k}:{len(v.faces)}t' for k, v in robot_meshes.items())}}}")
    print(f"[video] cup {len(cup_mesh.faces)}t, table {len(table_mesh.faces)}t")

    return robot_meshes, cup_mesh, table_mesh, mode
