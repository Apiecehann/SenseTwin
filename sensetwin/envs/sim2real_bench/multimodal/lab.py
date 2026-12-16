"""Render-only lab geometry. These primitives enter the same RGB and Z passes."""

import mujoco as mj
import numpy as np


def prepare_lab(model, code):
    # Multi-sample depth resolves a subpixel sample rather than the centre ray.
    # Use one sample per pinhole pixel for both depth and RGB.
    model.vis.quality.offsamples = 0
    model.vis.headlight.ambient[:] = 0.52
    model.vis.headlight.diffuse[:] = 0.55
    model.vis.headlight.specular[:] = 0.08
    for i in range(model.ngeom):
        geom = model.geom(i)
        name = geom.name or ""
        if (
            name in ("table", "desk_mat_col", "desk_mat", "desk", "desk_top")
            or model.body(geom.bodyid[0]).name == "table"
        ):
            # Keep the original collision shape, render the common felt surface instead.
            geom.rgba[3] = 0
        if code == "D08":
            if name == "paper":
                geom.rgba[:3] = [0.87, 0.83, 0.72]
            elif name.startswith(("stile", "rail", "cross", "return", "ear")):
                geom.rgba[:3] = [0.50, 0.29, 0.13]
            elif name in ("lip", "support") or name.startswith("board"):
                geom.rgba[:3] = [0.37, 0.42, 0.46]
            elif "hook" in name.lower():
                geom.rgba[:3] = [0.72, 0.67, 0.54]
        if name.startswith(("ring_", "lid_")):
            geom.rgba[:3] = [0.72, 0.56, 0.33]
        if name.startswith(("tray_", "bag_")):
            geom.rgba[:3] = [0.16, 0.36, 0.49]


def lab_visuals(scene):
    # Same perimeter and floor dimensions as mesh_kit.install_lab_studio.
    # The material model is diffuse here. No new collision pairs are introduced.
    def box(center, extent, rgb):
        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError("Scene exceeds render capacity")
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_BOX,
            np.array(extent, dtype=float) * 0.5,
            np.asarray(center, dtype=float),
            np.eye(3).ravel(),
            np.array([*rgb, 1.0], dtype="f"),
        )
        geom.objtype = mj.mjtObj.mjOBJ_UNKNOWN
        geom.objid = -1
        geom.segid = scene.ngeom
        scene.ngeom += 1

    metal = (0.48, 0.50, 0.52)
    cloth = (0.145, 0.157, 0.18)
    box((0.335, 0, -0.0133), (0.96, 1.35, 0.0254), (0.235, 0.25, 0.27))
    box((0.34, 0.0, -0.791), (8.0, 8.0, 0.02), (0.12, 0.13, 0.14))
    for x in (-0.24, 1.38):
        box((x, 0, 0.245), (0.008, 1.76, 2.01), cloth)
    for y in (-0.84, 0.84):
        box((0.57, y, 0.245), (1.62, 0.008, 2.01), cloth)
    for x in (-0.165, 0.835):
        box((x, 0.0, -0.0203), (0.04, 1.43, 0.04), metal)
    for y in (-0.695, 0.695):
        box((0.335, y, -0.0203), (0.96, 0.04, 0.04), metal)
