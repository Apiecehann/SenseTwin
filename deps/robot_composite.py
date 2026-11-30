"""Compose downloaded arms (official FR3, Panda, Flexiv) with a converted Robotiq 2F-85 gripper."""

from __future__ import annotations

import math
from pathlib import Path
from pxr import Gf, Usd, UsdGeom, UsdPhysics


def _find_prim_by_name(stage: Usd.Stage, root_prim: Usd.Prim, name: str) -> Usd.Prim:
    for prim in Usd.PrimRange(root_prim):
        if prim.GetName() == name:
            return prim
    return Usd.Prim()


def compose_robotiq(arm_source, gripper_source, destination, *, arm):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(destination))
    root = UsdGeom.Xform.Define(stage, "/Robot").GetPrim()
    root.GetReferences().AddReference(str(Path(arm_source).resolve()))
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    cache = UsdGeom.XformCache()

    if arm in ("franka", "fr3"):
        fr3_link7 = _find_prim_by_name(stage, root, "fr3_link7")
        if fr3_link7.IsValid():
            # Authentic Franka Research 3 (FR3) converted from official franka_description URDF.
            # Fix base joint body0 to world ([]) for consistent Newton articulation grounding.
            base_joint = _find_prim_by_name(stage, root, "fr3_base_joint")
            if base_joint.IsValid() and base_joint.IsA(UsdPhysics.FixedJoint):
                UsdPhysics.FixedJoint(base_joint).CreateBody0Rel().SetTargets([])

            # Match panda_instanceable.usd articulation self-collision flag (avoids convexHull
            # elbow/wrist overlap explosions while preserving 100% external obstacle & object contact).
            from pxr import Sdf
            fr3_link0 = _find_prim_by_name(stage, root, "fr3_link0")
            if fr3_link0.IsValid():
                if fr3_link0.HasAttribute("newton:selfCollisionEnabled"):
                    fr3_link0.GetAttribute("newton:selfCollisionEnabled").Set(False)
                else:
                    fr3_link0.CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
                fr3_link0.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)

            # Official FR3 joint torque limits [N*m] from fr3/joint_limits.yaml (j1..j4=87, j5..j7=12)
            fr3_effort = {
                "fr3_joint1": 87.0, "fr3_joint2": 87.0, "fr3_joint3": 87.0, "fr3_joint4": 87.0,
                "fr3_joint5": 12.0, "fr3_joint6": 12.0, "fr3_joint7": 12.0,
            }
            for prim in Usd.PrimRange(root):
                if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in fr3_effort:
                    UsdPhysics.Joint(prim).CreateCollisionEnabledAttr().Set(False)
                    drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
                    drive.CreateTypeAttr().Set("force")
                    drive.CreateStiffnessAttr().Set(400.0 / math.degrees(1.0))
                    drive.CreateDampingAttr().Set(80.0 / math.degrees(1.0))
                    drive.CreateMaxForceAttr().Set(fr3_effort[prim.GetName()])

            flange = fr3_link7
            link8 = _find_prim_by_name(stage, root, "fr3_link8")
            if link8.IsValid():
                flange_world = cache.GetLocalToWorldTransform(link8)
            else:
                # Official FR3 kinematics.yaml: joint8 = (0, 0, 0.107), rpy = (0, 0, 0)
                t_l7_l8 = Gf.Matrix4d(1.0)
                t_l7_l8.SetTranslate(Gf.Vec3d(0.0, 0.0, 0.107))
                flange_world = t_l7_l8 * cache.GetLocalToWorldTransform(flange)

            # In MuJoCo Menagerie 2f85.xml, `base` has an internal -90 deg Z rotation relative to `base_mount`.
            # Mounting `gripper` (`base_mount`) at +45 deg around flange +Z cancels -90 deg to net -45 deg,
            # so `/Robot/gripper/Geometry/base_mount/base` aligns EXACTLY with real lab FR3+Robotiq+D405
            # hand-eye calibration (`hand_eye_wrist.npy`: camera at -45 deg, jaws along +45/-135 deg) AND
            # matches `panda_hand`'s -45 deg flange yaw to 0.00 deg!
            rot_p45 = Gf.Matrix4d(1.0)
            rot_p45.SetRotate(Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), 45.0))
            world = rot_p45 * flange_world
        else:
            # Legacy Panda fallback (only if a caller explicitly passes panda_instanceable.usd)
            flange = stage.GetPrimAtPath("/Robot/panda_link7")
            mount = stage.GetPrimAtPath("/Robot/panda_hand")
            world = cache.GetLocalToWorldTransform(mount)
            for path in (
                "/Robot/panda_hand",
                "/Robot/panda_leftfinger",
                "/Robot/panda_rightfinger",
                "/Robot/panda_link7/panda_hand_joint",
            ):
                stage.OverridePrim(path).SetActive(False)
    elif arm == "flexiv":
        flange = stage.GetPrimAtPath("/Robot/flange")
        world = cache.GetLocalToWorldTransform(flange)
    else:
        raise ValueError(arm)

    gripper = UsdGeom.Xform.Define(stage, "/Robot/gripper")
    gripper.GetPrim().GetReferences().AddReference(str(Path(gripper_source).resolve()))
    gripper.ClearXformOpOrder()
    gripper.AddTransformOp().Set(world)
    for prim in Usd.PrimRange(gripper.GetPrim()):
        for schema in prim.GetAppliedSchemas():
            if schema.endswith("ArticulationRootAPI"):
                prim.RemoveAppliedSchema(schema)
    for prim in list(Usd.PrimRange(gripper.GetPrim())):
        if prim.GetTypeName() == "MjcActuator":
            # The task's joint PD drives own the command. The source MJCF
            # actuator expects a separate 0..255 tendon control channel.
            prim.SetActive(False)
    for prim in Usd.PrimRange(gripper.GetPrim()):
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName().endswith("_driver_joint"):
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateTypeAttr().Set("force")
            drive.CreateStiffnessAttr().Set(50.0 / math.degrees(1.0))
            drive.CreateDampingAttr().Set(1.0 / math.degrees(1.0))
            drive.CreateMaxForceAttr().Set(2.5)
            drive.CreateTargetPositionAttr().Set(0.0)
    mount_body = stage.GetPrimAtPath("/Robot/gripper/Geometry/base_mount")
    stage.OverridePrim(
        "/Robot/gripper/Geometry/base_mount/PhysicsFixedJoint"
    ).SetActive(False)
    cache.Clear()
    local = (
        cache.GetLocalToWorldTransform(mount_body)
        * cache.GetLocalToWorldTransform(flange).GetInverse()
    )
    joint = UsdPhysics.FixedJoint.Define(stage, "/Robot/gripper_attach")
    joint.CreateBody0Rel().SetTargets([flange.GetPath()])
    joint.CreateBody1Rel().SetTargets([mount_body.GetPath()])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*local.ExtractTranslation()))
    rot = local.ExtractRotationQuat()
    joint.CreateLocalRot0Attr().Set(
        Gf.Quatf(rot.GetReal(), Gf.Vec3f(*rot.GetImaginary()))
    )
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
    # Flatten the derived assembly: native spawning copies layer specs and can
    # otherwise reintroduce the gripper payload's deleted articulation schema.
    stage.Flatten().Export(str(destination))
    return str(destination.resolve())
