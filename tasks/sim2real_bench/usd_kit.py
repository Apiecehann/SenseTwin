"""Procedural PBR USD asset builder for the 25-task Sim2Real multimodal benchmark."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ASSET_ROOT = Path("/root/gpufree-data/dzh/assets/models/sim2real_bench")


def _quat_from_z_axis(axis: Sequence[float]) -> Gf.Quatf:
    ax, ay, az = [float(v) for v in axis]
    length = math.hypot(ax, ay, az)
    if length < 1e-8:
        return Gf.Quatf(1.0, 0.0, 0.0, 0.0)
    ax, ay, az = ax / length, ay / length, az / length
    dot = az
    if dot > 0.99999:
        return Gf.Quatf(1.0, 0.0, 0.0, 0.0)
    if dot < -0.99999:
        return Gf.Quatf(0.0, 1.0, 0.0, 0.0)
    cx, cy, cz = -ay, ax, 0.0
    w = 1.0 + dot
    n = math.sqrt(w * w + cx * cx + cy * cy + cz * cz)
    return Gf.Quatf(w / n, cx / n, cy / n, cz / n)


def _quat_from_euler_deg(rx: float, ry: float, rz: float) -> Gf.Quatf:
    rot = (
        Gf.Rotation(Gf.Vec3d(0, 0, 1), rz)
        * Gf.Rotation(Gf.Vec3d(0, 1, 0), ry)
        * Gf.Rotation(Gf.Vec3d(1, 0, 0), rx)
    )
    q = rot.GetQuat()
    return Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*[float(v) for v in q.GetImaginary()]))


class UsdBuilder:
    """Create a self-contained single-body or articulated USD asset with PBR materials."""

    def __init__(self, root_name: str, *, mass_kg: float = 0.15, kinematic: bool = False, articulated: bool = False):
        self.root_name = root_name
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.root = UsdGeom.Xform.Define(self.stage, f"/{root_name}").GetPrim()
        self.stage.SetDefaultPrim(self.root)
        if articulated:
            UsdPhysics.ArticulationRootAPI.Apply(self.root)
        else:
            rb = UsdPhysics.RigidBodyAPI.Apply(self.root)
            if kinematic:
                rb.CreateKinematicEnabledAttr(True)
            else:
                UsdPhysics.MassAPI.Apply(self.root).CreateMassAttr(float(mass_kg))
        self._mats: dict[str, UsdShade.Material] = {}
        self._count = 0
        # Default high-friction physics material for reliable parallel-jaw grasping
        self._phys_mat_path = f"/{self.root_name}/Materials/PhysicsMat"
        pmat = UsdShade.Material.Define(self.stage, self._phys_mat_path)
        pmapi = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
        pmapi.CreateStaticFrictionAttr(1.25)
        pmapi.CreateDynamicFrictionAttr(1.15)
        pmapi.CreateRestitutionAttr(0.05)
        self._phys_mat = pmat

    def set_friction(self, static_friction: float = 1.25, dynamic_friction: float = 1.15, restitution: float = 0.05):
        pmapi = UsdPhysics.MaterialAPI(self._phys_mat.GetPrim())
        pmapi.GetStaticFrictionAttr().Set(float(static_friction))
        pmapi.GetDynamicFrictionAttr().Set(float(dynamic_friction))
        pmapi.GetRestitutionAttr().Set(float(restitution))

    def material(
        self,
        name: str,
        color: tuple[float, float, float],
        *,
        roughness: float = 0.35,
        metallic: float = 0.0,
        opacity: float = 1.0,
        emissive: tuple[float, float, float] | None = None,
    ) -> UsdShade.Material:
        if name in self._mats:
            return self._mats[name]
        path = f"/{self.root_name}/Materials/{name}"
        mat = UsdShade.Material.Define(self.stage, path)
        sh = UsdShade.Shader.Define(self.stage, f"{path}/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
        if opacity < 0.99:
            sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.48)
        if emissive is not None:
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        self._mats[name] = mat
        return mat

    def _bind(self, prim: Usd.Prim, mat: UsdShade.Material | None, color: tuple[float, float, float] | None):
        if color is not None:
            UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if mat is not None:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)

    def _apply_collider(self, prim: Usd.Prim):
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            self._phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
        )

    def _next(self, prefix: str) -> str:
        self._count += 1
        return f"{prefix}_{self._count}"

    def add_box(
        self,
        pos: Sequence[float],
        size: Sequence[float],
        *,
        name: str | None = None,
        parent: str | None = None,
        euler_deg: Sequence[float] = (0.0, 0.0, 0.0),
        mat: UsdShade.Material | None = None,
        color: tuple[float, float, float] = (0.7, 0.7, 0.7),
        collide: bool = True,
    ) -> Usd.Prim:
        base = parent or f"/{self.root_name}"
        nm = name or self._next("box")
        shape = UsdGeom.Cube.Define(self.stage, f"{base}/{nm}")
        shape.CreateSizeAttr(1.0)
        shape.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
        if any(abs(a) > 1e-6 for a in euler_deg):
            shape.AddOrientOp().Set(_quat_from_euler_deg(*euler_deg))
        shape.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in size]))
        self._bind(shape.GetPrim(), mat, color)
        if collide:
            self._apply_collider(shape.GetPrim())
        return shape.GetPrim()

    def add_cylinder(
        self,
        pos: Sequence[float],
        radius: float,
        height: float,
        *,
        name: str | None = None,
        parent: str | None = None,
        euler_deg: Sequence[float] = (0.0, 0.0, 0.0),
        mat: UsdShade.Material | None = None,
        color: tuple[float, float, float] = (0.7, 0.7, 0.7),
        collide: bool = True,
    ) -> Usd.Prim:
        base = parent or f"/{self.root_name}"
        nm = name or self._next("cyl")
        shape = UsdGeom.Cylinder.Define(self.stage, f"{base}/{nm}")
        shape.CreateRadiusAttr(float(radius))
        shape.CreateHeightAttr(float(height))
        shape.CreateAxisAttr("Z")
        shape.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
        if any(abs(a) > 1e-6 for a in euler_deg):
            shape.AddOrientOp().Set(_quat_from_euler_deg(*euler_deg))
        self._bind(shape.GetPrim(), mat, color)
        if collide:
            self._apply_collider(shape.GetPrim())
        return shape.GetPrim()

    def add_sphere(
        self,
        pos: Sequence[float],
        radius: float,
        *,
        name: str | None = None,
        parent: str | None = None,
        mat: UsdShade.Material | None = None,
        color: tuple[float, float, float] = (0.8, 0.3, 0.2),
        collide: bool = True,
    ) -> Usd.Prim:
        base = parent or f"/{self.root_name}"
        nm = name or self._next("sph")
        shape = UsdGeom.Sphere.Define(self.stage, f"{base}/{nm}")
        shape.CreateRadiusAttr(float(radius))
        shape.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
        self._bind(shape.GetPrim(), mat, color)
        if collide:
            self._apply_collider(shape.GetPrim())
        return shape.GetPrim()

    def add_segment(
        self,
        p0: Sequence[float],
        p1: Sequence[float],
        radius: float,
        *,
        name: str | None = None,
        parent: str | None = None,
        mat: UsdShade.Material | None = None,
        color: tuple[float, float, float] = (0.8, 0.82, 0.86),
        collide: bool = True,
    ) -> Usd.Prim:
        dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        length = math.hypot(dx, dy, dz)
        if length < 1e-6:
            return self.add_sphere(p0, radius, name=name, parent=parent, mat=mat, color=color, collide=collide)
        mid = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5)
        base = parent or f"/{self.root_name}"
        nm = name or self._next("seg")
        shape = UsdGeom.Cylinder.Define(self.stage, f"{base}/{nm}")
        shape.CreateRadiusAttr(float(radius))
        shape.CreateHeightAttr(float(length))
        shape.CreateAxisAttr("Z")
        shape.AddTranslateOp().Set(Gf.Vec3d(*mid))
        shape.AddOrientOp().Set(_quat_from_z_axis((dx, dy, dz)))
        self._bind(shape.GetPrim(), mat, color)
        if collide:
            self._apply_collider(shape.GetPrim())
        return shape.GetPrim()

    def add_hollow_cylinder(
        self,
        center_z: float,
        radius_bottom: float,
        radius_top: float,
        height: float,
        *,
        wall: float = 0.0035,
        segments: int = 20,
        closed_bottom: bool = True,
        mat: UsdShade.Material | None = None,
        color: tuple[float, float, float] = (0.85, 0.94, 0.99),
        collide: bool = True,
        prefix: str = "wall",
    ):
        r_mid = 0.5 * (radius_bottom + radius_top)
        tilt_deg = math.degrees(math.atan2(radius_top - radius_bottom, height))
        chord = 2.0 * r_mid * math.sin(math.pi / segments) * 1.06
        for i in range(segments):
            th = 2.0 * math.pi * i / segments
            x = r_mid * math.cos(th)
            y = r_mid * math.sin(th)
            self.add_box(
                (x, y, center_z),
                (wall, chord, height),
                name=f"{prefix}_{i}",
                euler_deg=(0.0, tilt_deg, math.degrees(th)),
                mat=mat,
                color=color,
                collide=collide,
            )
        if closed_bottom:
            self.add_cylinder(
                (0.0, 0.0, center_z - height * 0.5 + wall * 0.5),
                radius_bottom,
                wall,
                name=f"{prefix}_bottom",
                mat=mat,
                color=color,
                collide=collide,
            )

    def add_ring(
        self,
        center: Sequence[float],
        major_radius: float,
        tube_radius: float,
        *,
        segments: int = 16,
        normal_axis: str = "X",
        mat: UsdShade.Material | None = None,
        color: tuple[float, float, float] = (0.85, 0.68, 0.22),
        collide: bool = True,
        prefix: str = "ring",
    ):
        pts = []
        for i in range(segments):
            th = 2.0 * math.pi * i / segments
            c, s = major_radius * math.cos(th), major_radius * math.sin(th)
            if normal_axis == "X":
                pts.append((center[0], center[1] + c, center[2] + s))
            elif normal_axis == "Y":
                pts.append((center[0] + c, center[1], center[2] + s))
            else:
                pts.append((center[0] + c, center[1] + s, center[2]))
        for i in range(segments):
            self.add_segment(
                pts[i], pts[(i + 1) % segments], tube_radius,
                name=f"{prefix}_{i}", mat=mat, color=color, collide=collide
            )

    def add_body(self, name: str, pos: Sequence[float], *, mass_kg: float = 0.08, kinematic: bool = False) -> str:
        path = f"/{self.root_name}/{name}"
        xf = UsdGeom.Xform.Define(self.stage, path)
        xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
        rb = UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        if kinematic:
            rb.CreateKinematicEnabledAttr(True)
        else:
            UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(float(mass_kg))
        return path

    def add_revolute_joint(
        self,
        name: str,
        body0: str,
        body1: str,
        *,
        axis: str = "Z",
        pos0: Sequence[float] = (0, 0, 0),
        pos1: Sequence[float] = (0, 0, 0),
        lower_deg: float = -180.0,
        upper_deg: float = 180.0,
    ):
        j = UsdPhysics.RevoluteJoint.Define(self.stage, f"/{self.root_name}/{name}")
        j.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
        j.CreateBody1Rel().SetTargets([Sdf.Path(body1)])
        j.CreateAxisAttr(axis)
        j.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in pos0]))
        j.CreateLocalPos1Attr().Set(Gf.Vec3f(*[float(v) for v in pos1]))
        j.CreateLowerLimitAttr(float(lower_deg))
        j.CreateUpperLimitAttr(float(upper_deg))
        return j

    def add_prismatic_joint(
        self,
        name: str,
        body0: str,
        body1: str,
        *,
        axis: str = "X",
        pos0: Sequence[float] = (0, 0, 0),
        pos1: Sequence[float] = (0, 0, 0),
        lower_m: float = -0.1,
        upper_m: float = 0.1,
    ):
        j = UsdPhysics.PrismaticJoint.Define(self.stage, f"/{self.root_name}/{name}")
        j.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
        j.CreateBody1Rel().SetTargets([Sdf.Path(body1)])
        j.CreateAxisAttr(axis)
        j.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in pos0]))
        j.CreateLocalPos1Attr().Set(Gf.Vec3f(*[float(v) for v in pos1]))
        j.CreateLowerLimitAttr(float(lower_m))
        j.CreateUpperLimitAttr(float(upper_m))
        return j

    def export(self, rel_name: str) -> str:
        ASSET_ROOT.mkdir(parents=True, exist_ok=True)
        out = ASSET_ROOT / f"{rel_name}.usda"
        out.parent.mkdir(parents=True, exist_ok=True)
        self.stage.GetRootLayer().Export(str(out))
        return str(out)
