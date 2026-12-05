"""Deformable vertices drawn through the renderer's own point binding."""

from __future__ import annotations

from typing import Any

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade


class ParticleMeshVisual:
    """The simulated particles of a soft body, as one mesh in the RTX scene.

    The mesh is authored into the live USD stage the renderer exports, and
    its per-frame points are written twice: into that stage, so a scene
    rebuilt after an appearance edit carries the current deformation rather
    than the rest pose, and through a native point binding, which is what
    the frames between rebuilds are drawn from. A binding belongs to one
    export, so it is dropped and re-created when the renderer reports one.
    """

    def __init__(
        self,
        renderer: Any,
        points: np.ndarray,
        triangles: np.ndarray,
        color: tuple[float, float, float] = (0.57, 0.24, 0.62),
        style: str | None = None,
    ) -> None:
        """Authors the mesh and its material into the renderer's live stage."""
        self.renderer = renderer
        self.style = style
        self.triangles = np.asarray(triangles, dtype=np.int32)
        self.binding = None
        self.normal_binding = None
        self.bound_epoch: int | None = None
        # Inherit the same scene partition as the environment's cameras.
        self.path = "/World/envs/env_0/AudioDeformable"
        stage = self.stage
        points = np.asarray(points, dtype=np.float32)
        self.mesh = UsdGeom.Mesh.Define(stage, self.path)
        self.mesh.CreatePointsAttr(points)
        self.mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
        self.mesh.CreateFaceVertexIndicesAttr(
            np.asarray(triangles, dtype=np.int32).flatten()
        )
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.CreateExtentAttr(
            np.stack((np.min(points, axis=0), np.max(points, axis=0)))
        )
        self._author_material(stage, color)
        if style:
            self._author_surface(points)

    @property
    def stage(self) -> Any:
        """The live USD stage this visual authors into."""
        return self.renderer.stage

    def _author_material(self, stage: Any, color: Any) -> None:
        """Defines the preview surface the mesh is drawn with."""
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

    def _author_surface(self, points: np.ndarray) -> None:
        """Adds the scene's own surface finish and vertex normals."""
        from sensetwin.content.audio_surface_finish import (
            finish_surface,
            surface_normals,
        )

        finish_surface(self.mesh, points, self.style)
        self.mesh.CreateNormalsAttr(surface_normals(points, self.triangles))
        self.mesh.SetNormalsInterpolation("vertex")

    def bind(self) -> None:
        """Creates the native point bindings for the scene's current export.

        Raises:
            RuntimeError: If the mesh is not in the loaded scene, which means it
                was authored after the last export and no refresh followed.
        """
        native = self.renderer.native
        binding = native.bind_array_attribute(
            [self.path], "points", dtype="float32", shape=(3,)
        )
        if binding is None:
            raise RuntimeError(
                f"{self.path} is not in the renderer's loaded scene; a "
                "deformable visual is authored before the scene is "
                "refreshed, so the mesh was written after the last export"
            )
        self.binding = binding
        self.bound_epoch = self.renderer.export_epoch
        if not self.style:
            return
        self.normal_binding = native.bind_array_attribute(
            [self.path], "normals", dtype="float32", shape=(3,)
        )

    def update(self, points: np.ndarray) -> None:
        """Writes one frame's deformation into the stage and the binding."""
        points = np.asarray(points, dtype=np.float32)
        normals = self._normals(points)
        self.mesh.GetPointsAttr().Set(points)
        self.mesh.GetExtentAttr().Set(
            np.stack((points.min(0), points.max(0)))
        )
        if self.bound_epoch != self.renderer.export_epoch:
            self._forget()
        if self.binding is None and self.renderer.is_loaded:
            self.bind()
        if self.binding is not None:
            self.binding.write([points])
        if self.normal_binding is not None:
            self.normal_binding.write([normals])

    def _normals(self, points: np.ndarray) -> np.ndarray | None:
        """Returns the frame's vertex normals, and writes them to the stage."""
        if not self.style:
            return None
        from sensetwin.content.audio_surface_finish import surface_normals

        normals = surface_normals(points, self.triangles)
        self.mesh.GetNormalsAttr().Set(normals)
        return normals

    def _forget(self) -> None:
        """Drops bindings whose scene was replaced; those handles are gone."""
        self.binding = None
        self.normal_binding = None
        self.bound_epoch = None

    def close(self) -> None:
        """Releases the native bindings this visual still owns."""
        if self.bound_epoch != self.renderer.export_epoch:
            self._forget()
            return
        for binding in (self.normal_binding, self.binding):
            if binding is not None:
                binding.unbind()
        self._forget()
