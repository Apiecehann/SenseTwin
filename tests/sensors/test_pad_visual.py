"""The pads' own geometry, and the stage prims that let a renderer draw them."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.tactile.pad import lattice_pad
from sensetwin.sensors.tactile.pad_visual import author_pad_visuals, pad_visual_mesh


def _spec(rig, bind: str = "panda_leftfinger", name: str = "left") -> SimpleNamespace:
    return SimpleNamespace(name=name, bind=bind, frame=np.eye(4), rig=lambda: rig)


def test_the_drawn_pad_is_the_coat_with_its_normals_outward() -> None:
    # The coat is the contact face at z = 0 and the body extends to +z, so a correctly wound coat faces -z. Inward
    # normals are not a cosmetic detail: a face lit from behind reads as a hole in a grey slab.
    rig = lattice_pad()
    points, triangles = pad_visual_mesh(_spec(rig))
    assert points.shape[1] == 3 and triangles.shape[1] == 3
    assert len(triangles) > 100
    a, b, c = (points[triangles[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    assert float(normals[:, 2].mean()) < -0.9
    # a 40 mm pad, in its own frame; the mesh is float32, hence the tolerance
    assert abs(float(np.abs(points[:, :2]).max()) - 0.02) < 1e-6


def test_a_pad_is_written_under_the_finger_link_it_is_glued_to() -> None:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot")
    UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot/panda_leftfinger")
    written = author_pad_visuals(stage, [_spec(lattice_pad())])
    assert written == ("/World/envs/env_0/Robot/panda_leftfinger/TactilePad_left",)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(written[0]))
    assert mesh and len(mesh.GetFaceVertexCountsAttr().Get()) > 100


def test_a_pad_whose_body_is_not_in_the_scene_is_refused() -> None:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot")
    try:
        author_pad_visuals(stage, [_spec(lattice_pad(), bind="panda_nothing")])
    except RuntimeError as error:
        assert "panda_nothing" in str(error)
    else:  # pragma: no cover - the assertion above is the test
        raise AssertionError("a pad glued to a body the scene does not have was drawn anyway")
