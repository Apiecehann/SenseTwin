"""Recorded deformable vertices in the existing OVRTX factory renderer."""

import numpy as np
from pxr import UsdGeom, UsdShade, Sdf, Gf


class ParticleMeshVisual:
    def __init__(self, env, points, triangles, color=(0.57, 0.24, 0.62), style=None):
        self.binding = None
        self.normal_binding = None
        self.style = style
        self.triangles = np.asarray(triangles, dtype=np.int32)
        self.bound_renderer = None
        entries = env.scene.sim.render_context._renderer_entries
        self.backend = next(
            (r for _, r in entries if hasattr(r, "invalidate_stage")), None
        )
        if self.backend is None:
            return
        # Inherit the same scene partition as the environment's cameras.
        self.path = "/World/envs/env_0/AudioDeformable"
        stage = self.backend._stage
        self.mesh = UsdGeom.Mesh.Define(stage, self.path)
        self.mesh.CreatePointsAttr(np.asarray(points, dtype=np.float32))
        self.mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
        self.mesh.CreateFaceVertexIndicesAttr(
            np.asarray(triangles, dtype=np.int32).flatten()
        )
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.CreateExtentAttr(
            np.stack((np.min(points, axis=0), np.max(points, axis=0)))
        )
        material = UsdShade.Material.Define(stage, self.path + "Material")
        shader = UsdShade.Shader.Define(stage, self.path + "Material/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*color)
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(material)
        if style:
            from sensetwin.sim.deps.audio_surface_finish import finish_surface, surface_normals
            finish_surface(self.mesh, points, style)
            self.mesh.CreateNormalsAttr(surface_normals(points, self.triangles))
            self.mesh.SetNormalsInterpolation('vertex')
        self.backend.invalidate_stage()

    def bind(self):
        if self.backend is not None:
            self.binding = self.backend._renderer.bind_array_attribute(
                [self.path], "points", dtype="float32", shape=(3,)
            )
            self.bound_renderer = self.backend._renderer
            if self.style:
                self.normal_binding = self.backend._renderer.bind_array_attribute(
                    [self.path], "normals", dtype="float32", shape=(3,))

    def update(self, points):
        if self.backend is None:
            return
        points = np.asarray(points, dtype=np.float32)
        # Stage reloads (new cameras or appearance variants) must reconstruct
        # the current deformation, not the mesh's initial state.
        self.mesh.GetPointsAttr().Set(points)
        normals = None
        if self.style:
            from sensetwin.sim.deps.audio_surface_finish import surface_normals
            normals = surface_normals(points, self.triangles)
            self.mesh.GetNormalsAttr().Set(normals)
        self.mesh.GetExtentAttr().Set(np.stack((points.min(0), points.max(0))))
        if self.binding is not None and (
            self.backend._stage_dirty
            or self.bound_renderer is not self.backend._renderer
        ):
            self.close()
        if (
            self.binding is None
            and self.backend._loaded is not None
            and not self.backend._stage_dirty
        ):
            self.bind()
        if self.binding is not None:
            self.binding.write([points])
        if self.normal_binding is not None:
            self.normal_binding.write([normals])

    def close(self):
        if self.normal_binding is not None and self.bound_renderer is self.backend._renderer:
            self.normal_binding.unbind()
        if self.binding is not None and self.bound_renderer is self.backend._renderer:
            self.binding.unbind()
        self.normal_binding = None
        self.binding = self.bound_renderer = None
