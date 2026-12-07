"""The pads' own geometry, and the stage prims that let a renderer draw them."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.tactile.pad import lattice_pad
from sensetwin.sensors.tactile.pad_visual import author_pad_visuals, pad_visual_mesh


def _spec(rig, bind: str = "panda_leftfinger", name: str = "left") -> SimpleNamespace:
    return SimpleNamespace(name=name, bind=bind, frame=np.eye(4), rig=lambda: rig)


def test_the_drawn_pad_is_the_whole_body_and_its_normals_point_outward() -> None:
    # A pad is a 40 x 40 x 5.9253 mm slab, and the *slab* is what a picture has to show: its coat alone is a plane, and
    # a plane on a jaw faces the object, so a scene camera sees it edge-on and the sensor looks absent, which is the
    # failure drawing it was meant to end. Every face is wound away from the body's centre; inward normals read as holes.
    rig = lattice_pad()
    points, triangles = pad_visual_mesh(_spec(rig))
    assert points.shape[1] == 3 and triangles.shape[1] == 3
    body = np.asarray(rig.rest_vertices(), np.float64)
    assert np.allclose(points.min(0), body.min(0), atol=1e-6)
    assert np.allclose(points.max(0), body.max(0), atol=1e-6)
    assert len(triangles) > len(rig.coat_faces), "the coat alone is not the body"
    a, b, c = (points[triangles[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    outward = (normals * ((a + b + c) / 3.0 - body.mean(axis=0))).sum(axis=1)
    assert float((outward > 0.0).mean()) > 0.99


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
