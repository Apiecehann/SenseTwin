"""Three opaque canisters sorted by the privileged expert."""

import math
from functools import lru_cache

import numpy as np

from .aud01_props import export, textured
from .aud03_fill import DEFAULT, FILLS, evidence, inventory, particles, shell
from .aud03_motion import PICK_X, Y, ZONE_X, factory
from .harness import BenchTaskDef, TaskAudioMeta
from .mesh_kit import MeshAsset
from .randomization import (
    EpisodeSpec, pose7_from_xyzyaw, sample_arm_joint_noise,
)
from .task_kit import obj_pos, obj_quat_xyzw, quat_up_z, rigid_cfg


MARKERS = ("red", "yellow", "blue")
COLORS = ((0.74, 0.044, 0.025), (0.90, 0.63, 0.025), (0.032, 0.20, 0.62))


@lru_cache(None)
def block(index):
    tag = MARKERS[index]
    a = MeshAsset("Marker" + tag.title(), kinematic=True)
    mat = textured(a, "beech_" + tag, COLORS[index], 0.52)
    center = (0, 0, 0.020)
    a.add_beveled_box("beech_cube", center, (0.040,) * 3, mat, bevel=0.0025)
    a.add_col_box("cube", center, (0.040,) * 3)
    return export(a)


def entities():
    out = {}
    poses = {}
    for i, y in enumerate(Y):
        xyz = (PICK_X, y, 0.001)
        poses[f"tin_{i}"] = pose7_from_xyzyaw(*xyz)
        out[f"tin_{i}"] = rigid_cfg(f"OpaqueTin_{i}", shell(), xyz)
        out[f"marker_{i}"] = rigid_cfg(
            f"WoodBlock_{i}", block(i), (0.420, y - 0.065, 0), kinematic=True
        )
    out.update(particles(poses))
    return out


def sample(rng, variant_id, seed):
    poses = {}
    starts = []
    for i, y in enumerate(Y):
        xy = np.array([PICK_X, y]) + rng.uniform(-0.008, 0.008, 2)
        starts.append(xy.tolist())
        poses[f"tin_{i}"] = pose7_from_xyzyaw(
            *xy, 0.001, rng.uniform(-math.pi, math.pi)
        )
    classes = np.roll(rng.permutation(3), variant_id % 3).tolist()
    for key, _, xyz in inventory(poses, classes):
        poses[key] = pose7_from_xyzyaw(*xyz)
    return EpisodeSpec(
        seed=seed,
        variant_id=variant_id,
        entity_poses=poses,
        robot_joint_noise=sample_arm_joint_noise(
            rng, "franka_robotiq", scale_rad=0.018
        ),
        params={"contents": classes, "source_xy": starts},
    )


def _motion(trace):
    if not trace:
        return dict(shake_base_z_range_m=[], shake_y_half_span_mm=0.)
    _, y, z = np.array(trace).T
    return dict(
        shake_base_z_range_m=np.round([z.min(), z.max()], 4).tolist(),
        shake_y_half_span_mm=round(float(np.ptp(y) * 500), 2),
    )


def _result(c, i, target):
    pos = obj_pos(c, f"tin_{i}")
    up = quat_up_z(obj_quat_xyzw(c, f"tin_{i}"))
    err = np.linalg.norm(pos[:2] - (ZONE_X, Y[target]))
    strokes = sum(v > 0.021 for v in c.stroke_spans[i])
    fill = evidence(c, i, target)
    choice = c.guesses[i]
    return dict(
        contents=FILLS[target].name,
        expert_class=FILLS[choice].name if choice is not None else None,
        marker=MARKERS[target],
        placement_error_m=round(float(err), 4),
        physical_strokes=strokes,
        up_z=round(up, 3),
        height_m=round(float(pos[2]), 4),
        success=all((
            choice == target, strokes == 4, err < 0.035, up > 0.93,
            abs(pos[2]) < 0.012, fill["retained"],
        )),
        **_motion(c.shake_positions[i]),
        **fill,
    )


def check(c):
    contents = c.ep_spec.params.get("contents", DEFAULT)
    details = [_result(c, i, t) for i, t in enumerate(contents)]
    return all(d["success"] for d in details), {"canisters": details}


def shake_sort():
    from .score_aud import Sorting

    task = BenchTaskDef(
        task_id="aud_03_shake_classify_canister",
        modality="audio",
        robot_mode="franka_robotiq",
        title_en="Shake and sort three sealed aluminium tea canisters",
        title_zh="摇罐听声归位",
        duration_s=48.0,
        build_entities=entities,
        controller_factory=factory,
        sample_episode=sample,
        check_success=check,
        num_variants=3,
        audio_meta=TaskAudioMeta(
            material="metal_3",
            mechanism="granular",
            mass_kg=0.06,
            prompt="Shake three sealed tins and sort by contents.",
        ),
        camera_eye=(1.10, -0.16, 0.55),
        camera_lookat=(0.49, 0, 0.087),
        camera_fov=46.0,
        video_width=640,
        video_height=640,
    )
    task._audio_tracker = Sorting
    return task
