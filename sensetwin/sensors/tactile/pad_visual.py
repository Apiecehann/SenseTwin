"""The pads as a stage renderer can see them: one mesh per fingertip, authored into the scene's USD.

**A pad is physics before it is a picture, and until this module existed it was only physics.** A tactile entry states a
*body* to glue its gel to and a frame in that body, and the scene builder turns the pair into a Warp soft body — a tet
mesh the solver integrates, with no prim of its own. A stage renderer draws prims, so a run with pads drew the fingers and
the object with the gel missing: the 4 mm of silicone read as a gap between a fingertip and whatever it was holding,
which is indistinguishable from a floating object in a run that carries no pads at all.

**What is drawn is the pad's whole surface, at rest** — its coat, its side walls and the mounting face, i.e. the closed
boundary of the tets the solver integrates. The coat alone was the first draft and it was the wrong picture for the
reason a pad exists: a coat is a *plane*, and a pad mounted on a jaw has that plane facing the object, so a scene camera
sees it edge-on — a two-pixel line at the fingertip that reads as no pad at all. The slab is what a person recognises as
a sensor, and its thickness is the standoff the jaw's grasp geometry is built on.

The mesh does **not** follow the gel's deformation: the renderer reads the stage's geometry when it opens it, and a pad
compresses by the press, which is 1 mm of a 4 mm body. So a rendered grip shows where the pads *are*; the squeeze itself
is what the pad tier's pictures are for.

**And it is a re-exported name rather than a hook inside the sensors.** The pads are a run's declaration and the stage is
the environment's; this module takes both and writes one mesh per pad per environment, which is the whole of the
connection. A run that draws with no stage renderer declares no camera that reads the stage and calls nothing.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from sensetwin.sensors.tactile.pad_topology import boundary_faces

__all__ = [
    "PAD_VISUAL_COLOUR",
    "author_pad_visuals",
    "pad_visual_mesh",
]

PAD_VISUAL_COLOUR: tuple[float, float, float] = (0.36, 0.52, 0.46)
"""The gel's paint, as **linear** RGB [-]: a silicone green-grey, distinct from the hand's white and the objects' paint.

Read the same way every other primitive in these scenes is — ``primvars:displayColor`` is what the tracer takes and a
bound ``UsdPreviewSurface`` is what an RTX renderer takes, so the surface is authored with both (see
:data:`sensetwin.envs.kit_objects.CUBE_COLOUR` for why a primitive is normally the primvar alone). A pad is small and sits
between two white surfaces, so its colour is what makes it legible in a frame at all.
"""

PAD_MESH_NAME: str = "TactilePad"
"""Prim name the pad's mesh takes under its finger link — one per pad, suffixed with the pad's own name."""


def pad_visual_mesh(spec: Any) -> tuple[np.ndarray, np.ndarray]:
    """Returns a pad's surface as ``(points, triangles)`` in its **finger link's** frame [m].

    The pad's asset is stated in the pad's own frame — ``z = 0`` the contact face, ``+z`` into the finger — and the sensor
    entry states where that frame sits in the body (:attr:`TactileSensorCfg.frame`). Composing the two is the same
    transform :func:`sensetwin.envs.kit_geometry.pad_standoff` reads the pad's protrusion with, which is what makes the
    drawn face and the pressed face the same face.

    Args:
        spec: The pad's sensor spec, from ``SensorsCfg.pads()``.

    Returns:
        ``(n, 3)`` points and ``(m, 3)`` triangles, wound so each normal points away from the pad's body.
    """
    rig = spec.rig()
    rest = np.asarray(rig.rest_vertices(), dtype=np.float64)
    frame = np.asarray(spec.frame, dtype=np.float64)
    points = rest @ frame[:3, :3].T + frame[:3, 3]
    triangles = boundary_faces(np.asarray(rig.mesh.tets, np.int64))
    return _outward(points, triangles, rest.mean(axis=0) @ frame[:3, :3].T + frame[:3, 3])


def _outward(points: np.ndarray, triangles: np.ndarray, centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the triangles wound away from ``centre``, so the coat faces the object it presses.

    The coat's topology comes out of the tets' boundary (:func:`sensetwin.sensors.pad_topology.boundary_faces`), which
    states which faces are on the surface but not which way they face. The centre is the **body's**, not the coat's: the
    coat is one flat face of a slab, so a centroid of its own vertices lies in its plane and says nothing about which side
    the pad is. Measured on the shipped lattice, the coat is the plane ``z = 0`` and the stem fills ``z > 0``, so the
    body's centroid is on the stem's side and ``n . (face - centre)`` is negative for every correctly wound triangle.
    """
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if triangles.size == 0:
        raise ValueError("a pad's coat has no triangles, so there is nothing to draw")
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    normals = np.cross(b - a, c - a)
    inside = (normals * ((a + b + c) / 3.0 - centre)).sum(axis=1) < 0.0
    triangles[inside] = triangles[inside][:, ::-1]
    return points, triangles


def author_pad_visuals(stage: Any, pads: Sequence[Any]) -> tuple[str, ...]:
    """Writes one mesh per pad per environment under the finger link the pad is glued to.

    Args:
        stage: The scene's built USD stage.
        pads: The run's pad specs, from ``SensorsCfg.pads()``.

    Returns:
        The prim paths written, in pad then environment order.

    Raises:
        RuntimeError: If a pad's body names no prim under an environment's robot, which would otherwise be a pad that
            silently draws nowhere — the same failure, drawn twice.
    """
    written: list[str] = []
    for root in _env_roots(stage):
        material = _material(stage, root)
        for spec in pads:
            link = _link_prim(stage, root, spec.bind)
            path = f"{link.GetPath()}/{PAD_MESH_NAME}_{spec.name}"
            points, triangles = pad_visual_mesh(spec)
            _define_mesh(stage, path, points, triangles, material)
            written.append(path)
    return tuple(written)


def _env_roots(stage: Any) -> list[str]:
    """Returns every environment's prim path in the scene, e.g. ``['/World/envs/env_0']`` [-].

    Read off the stage rather than stated, because the count is the scene's and a run may clone more environments after
    this module was written. Only the environment children are taken: the same scope also holds the scene's light, which
    is not an environment and has no robot.
    """
    from sensetwin.sensors.vision.stage_appearance_names import STAGE_ENV_ROOT

    prim = stage.GetPrimAtPath(STAGE_ENV_ROOT)
    roots = [
        str(child.GetPath())
        for child in prim.GetChildren()
        if child.GetName().startswith("env_")
    ] if prim.IsValid() else []
    if not roots:
        raise RuntimeError(
            f"the pads are declared and {STAGE_ENV_ROOT!r} has no environment under it, so there is nothing to hang a "
            f"pad's mesh on"
        )
    return roots


def _link_prim(stage: Any, root: str, bind: str) -> Any:
    """Returns the prim of the body a pad is glued to, found by name under one environment's robot [-].

    By name, and the shallowest match wins: an articulation's bodies are its robot prim's own children, while a deeper
    prim with the same name would be geometry inside one of them.
    """
    from pxr import Usd

    found = [
        prim
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root))
        if prim.GetName() == bind
    ]
    if not found:
        raise RuntimeError(
            f"a pad is glued to body {bind!r} and environment {root!r} has no prim of that name; the pad would draw "
            f"nowhere"
        )
    return min(found, key=lambda prim: len(prim.GetPath().pathString.split("/")))


def _material(stage: Any, root: str) -> Any:
    """Authors (once) the pad's surface material for one environment and returns it [-].

    A ``UsdPreviewSurface`` with a roughness rather than a flat colour, so a pad reflects its surroundings the way the
    silicone does: the gel is the one soft, slightly waxy surface in these scenes, and a matte paint would read as another
    piece of the hand.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    scope = f"{root}/{PAD_MESH_NAME}Materials"
    UsdGeom.Scope.Define(stage, scope)
    material = UsdShade.Material.Define(stage, f"{scope}/gel")
    shader = UsdShade.Shader.Define(stage, f"{scope}/gel/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*PAD_VISUAL_COLOUR))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.42)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(0.6)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _define_mesh(stage: Any, path: str, points: np.ndarray, triangles: np.ndarray, material: Any) -> None:
    """Writes one pad's coat as a ``Mesh`` prim with flat face normals, bound to ``material``."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateSubdivisionSchemeAttr().Set("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.reshape(-1).astype(np.int32)))
    a, b, c = (points[triangles[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.repeat(normals, 3, axis=0).astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateExtentAttr(
        Vt.Vec3fArray([Gf.Vec3f(*points.min(axis=0).astype(float)), Gf.Vec3f(*points.max(axis=0).astype(float))])
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
