"""Define the A02 capsule dosing task and its entities."""

import math
from functools import partial

import numpy as np

from sensetwin.sim.backends.newton_builder import current_builder
from sensetwin.sim.backends.newton_materials import bind_materials
from sensetwin.sim.backends.newton_welds import Weld, WeldBank
from sensetwin.sim.upstream import resolve_symbol

from .aud01_props import capsule, receiving_cup, tea_jar
from .aud02_controller import factory
from .aud02_outcome import check
from .aud02_wrist import jar_lip, plan_wrist_stroke
from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import (
    EpisodeSpec,
    pose7_from_xyzyaw,
    sample_arm_joint_noise,
)
from .task_kit import rigid_cfg

__all__ = ["jar_lip", "pill_counting", "plan_wrist_stroke"]

JAR = (0.46, -0.12)
CUP = (0.47, 0.085)
COUNT = 6


def initial(b, c, yaw):
    poses = {
        "pill_bottle": pose7_from_xyzyaw(*b, 0.001, yaw),
        "steel_cup": pose7_from_xyzyaw(*c, 0, 0),
    }
    # Start with six separate rigid capsules inside the open jar.
    for i in range(COUNT):
        t = i * 2 * math.pi / COUNT + yaw
        poses[f"pill_{i}"] = pose7_from_xyzyaw(
            b[0] + 0.015 * math.cos(t), b[1] + 0.015 * math.sin(t), 0.020, 0
        )
    return poses


def entities(bank):
    bank.bind()
    _bind_jar_support()
    bind_materials(
        {
            "*/CapsulePill_*/Collision/capsule": {
                # Resolve the first contact with the thin steel floor before
                # a falling capsule can traverse its own radius.
                "ke": 18000.0,
                "kd": 450.0,
                "condim": 3,
                "mu": 0.16,
                "priority": 2,
            }
        }
    )
    out = {
        "pill_bottle": rigid_cfg("PillBottle", tea_jar(False), (*JAR, 0.001)),
        "steel_cup": rigid_cfg(
            "SteelCup", receiving_cup(), (*CUP, 0), kinematic=True
        ),
    }
    poses = initial(JAR, CUP, 0)
    for i in range(COUNT):
        out[f"pill_{i}"] = rigid_cfg(
            f"CapsulePill_{i}",
            capsule(),
            poses[f"pill_{i}"][:3],
            linear_damping=0.025,
            angular_damping=0.18,
        )
    return out


def _bind_jar_support():
    manager = resolve_symbol("NewtonManager")[0]
    event = resolve_symbol("PhysicsEvent")[0]
    handles = []

    def once(_payload=None):
        handles[0].deregister()
        _filter_bottom_bevel(current_builder())

    handles.append(manager.register_callback(once, event=event.MODEL_INIT))


def _filter_bottom_bevel(builder):
    # The floor cylinder supports the jar on the table. The coplanar bottom
    # bevel wedges also collide with it and can yield degenerate normals.
    # Keep each wedge active for capsules, the fingers, and other objects.
    indices = {label: i for i, label in enumerate(builder.shape_label)}
    for i, label in enumerate(builder.shape_label):
        root, _, wall = label.partition("/PillBottle/Collision/wall_")
        if wall.endswith("_0"):
            table = indices[f"{root}/Table/geometry/mesh"]
            builder.add_shape_collision_filter_pair(table, i)


def sample(rng, variant_id, seed):
    b = np.array(JAR) + rng.uniform(-0.014, 0.014, 2)
    c = np.array(CUP) + rng.uniform(-0.014, 0.014, 2)
    return EpisodeSpec(
        seed=seed,
        variant_id=0,
        entity_poses=initial(b, c, rng.uniform(-math.pi, math.pi)),
        robot_joint_noise=sample_arm_joint_noise(
            rng, "franka_robotiq", scale_rad=0.016
        ),
        params={
            "n_target": int(rng.integers(1, 5)),
            "jar_xy": b.tolist(),
            "cup_xy": c.tolist(),
        },
    )


def light_cup(stage):
    from pxr import UsdLux

    studio = "/World/envs/env_0/LabStudio/Light_"
    for name, power in (("OverheadKey", 1150.0), ("RimSpec", 860.0)):
        light = UsdLux.RectLight.Get(stage, studio + name)
        if light:
            light.GetIntensityAttr().Set(power)


def pill_counting():
    pack_welds = [
        Weld(f"packed_{i}", "PillBottle", f"CapsulePill_{i}", False)
        for i in range(COUNT)
    ]
    bank = WeldBank(
        [
            Weld(
                "jar_pinch",
                "Robot/gripper/Geometry/base_mount/base",
                "PillBottle",
                False,
            ),
            *pack_welds,
        ],
        1,
    )

    from .score_counting import Counting

    task = BenchTaskDef(
        task_id="aud_02_pill_counting",
        modality="audio",
        robot_mode="franka_robotiq",
        title_en="Acoustic capsule counting into a 304 steel cup",
        title_zh="听钢杯撞击声定量倒胶囊",
        duration_s=29.0,
        physics_substeps=12,
        build_entities=partial(entities, bank),
        post_scene_hook=light_cup,
        sample_episode=sample,
        controller_factory=partial(factory, bank=bank, jar=JAR, count=COUNT),
        check_success=partial(check, count=COUNT),
        audio_meta=TaskAudioMeta(
            material="metal_2",
            mechanism="impact",
            mass_kg=0.060,
            prompt=(
                "Discrete salt-weighted hard capsules click against thin "
                "stainless steel as the robot tips an open aluminium jar."
            ),
        ),
        contact_pairs=[
            (f"impact_{i}", (f"CapsulePill_{i}",), ("SteelCup",))
            for i in range(COUNT)
        ]
        + [
            (
                side + "_jar",
                ("/" + side + "_pad/",),
                ("/PillBottle/Collision/wall_",),
            )
            for side in ("left", "right")
        ],
        camera_eye=(1.09, -0.25, 0.51),
        camera_lookat=(0.51, -0.001, 0.105),
        camera_fov=44.0,
        video_width=640,
        video_height=640,
    )
    task.weld_bank = bank
    task._audio_tracker = Counting
    return task
