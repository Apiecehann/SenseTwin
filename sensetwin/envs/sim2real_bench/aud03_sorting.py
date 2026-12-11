"""Sort three visually identical tea canisters by their measured shake envelopes."""

import math
from functools import lru_cache

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .aud01_props import export, tea_jar, textured
from .harness import BenchTaskDef, TaskAudioMeta
from .mesh_kit import MeshAsset
from .randomization import EpisodeSpec, pose7_from_xyzyaw, sample_arm_joint_noise
from .servos import top_down_franka
from .task_kit import FrankaWaypoint, FrankaWaypointController, obj_pos, obj_quat_xyzw, poise_ready, quat_up_z, rigid_cfg


CLASSES = ("empty", "sand", "beads")
Y = (-0.115, 0.045, 0.205)
PICK_X = 0.525
MARK_X = 0.420
MARK_DY = -0.065
ZONE_X = 0.402


@lru_cache(None)
def block(index):
    # Same 40 mm bottom-anchored beech blank and 2.5 mm edge bevel as D01.
    tag = ("Red", "Yellow", "Blue")[index]
    a = MeshAsset("Marker" + tag, kinematic=True)
    color = ((0.74, 0.044, 0.025), (0.90, 0.63, 0.025), (0.032, 0.20, 0.62))[index]
    mat = textured(a, "beech_" + tag.lower(), color, 0.52)
    a.add_beveled_box("beech_cube", (0, 0, 0.020), (0.040,) * 3, mat, bevel=0.0025)
    a.add_col_box("cube", (0, 0, 0.020), (0.040,) * 3)
    return export(a)


def shake_sort():
    def entities():
        out = {}
        for i, y in enumerate(Y):
            out[f"tin_{i}"] = rigid_cfg(f"OpaqueTin_{i}", tea_jar(True), (PICK_X, y, 0.001))
            out[f"marker_{i}"] = rigid_cfg(f"WoodBlock_{i}", block(i), (MARK_X, y+MARK_DY, 0), kinematic=True)
        return out

    def sample(rng, variant_id, seed):
        poses = {}
        starts = []
        for i, y in enumerate(Y):
            xy = np.array([PICK_X, y]) + rng.uniform(-0.008, 0.008, 2)
            starts.append(xy.tolist())
            poses[f"tin_{i}"] = pose7_from_xyzyaw(*xy, 0.001, rng.uniform(-math.pi, math.pi))
        classes = np.roll(rng.permutation(3), variant_id % 3).tolist()
        return EpisodeSpec(
            seed=seed,
            variant_id=variant_id,
            entity_poses=poses,
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.018),
            params={"contents": classes, "source_xy": starts},
        )

    def factory(ctx):
        params = ctx.ep_spec.params
        contents = params.get("contents", [1, 2, 0])
        starts = params.get("source_xy", [(PICK_X, y) for y in Y])
        ctx.envelopes = [[] for _ in Y]
        ctx.guesses = [None] * 3
        ctx.stroke_spans = [[] for _ in Y]
        ctx.shake_positions = [[] for _ in Y]
        flat = top_down_franka(yaw=0.0, device=ctx.device)
        poise_ready(ctx, [(ctx.servo, (0.46, -0.09, 0.165), flat, 0.039)])
        def finish_retract(c):
            # Allow the final retreat and a short settled view on every assignment.
            c.episode_end_step = c.step_idx + round(2.5 / c.dt)

        w = []
        for i, (x, y) in enumerate(starts):

            def begin(c, i=i):
                c.shake_origin = obj_pos(c, f"tin_{i}")
                c.shake_prev = c.shake_origin.copy()
                c.shake_speed = 0.0
                c.stroke_loudness = []
                c.impact_latched = False

            def listen(c, k, i=i):
                pos = obj_pos(c, f"tin_{i}")
                c.shake_positions[i].append(pos.copy())
                speed = np.linalg.norm(pos - c.shake_prev) / c.dt
                accel = abs(speed - c.shake_speed) / c.dt
                airborne = pos[2] > 0.055
                loud = 0.0
                if airborne and contents[i] == 1:
                    loud = min(0.75, 2.4 * speed)
                if airborne and contents[i] == 2 and not c.impact_latched and accel > 1.1 and speed > 0.1:
                    loud = 0.98
                    c.impact_latched = True
                    c.emit(0.014, "bead_wall_impact")
                if loud > 0:
                    c.custom_activity = loud
                    c.custom_speed = speed
                c.stroke_loudness.append(loud)
                c.shake_prev = pos
                c.shake_speed = speed

            def end(c, i=i):
                span = float(np.linalg.norm(c.shake_prev[:2] - c.shake_origin[:2]))
                c.stroke_spans[i].append(span)
                c.envelopes[i].extend(c.stroke_loudness)

            def classify(c, i=i):
                trace = np.asarray(c.envelopes[i])
                peak = float(trace.max(initial=0))
                c.guesses[i] = 2 if peak > 0.85 else (1 if np.count_nonzero(trace > 0.035) >= 4 else 0)

            def capture_grasp(c, i=i):
                hand = c.servo.hand_rot()[0].cpu().numpy()
                tin = Rotation.from_quat(obj_quat_xyzw(c,f"tin_{i}"))
                up = tin.apply([0,0,1])
                axis = np.cross(up,[0,0,1])
                norm = np.linalg.norm(axis)
                correction = Rotation.from_rotvec(axis * math.atan2(norm,up[2])/max(norm,1e-12))
                c.place_rot = torch.as_tensor(correction.as_matrix() @ hand, device=c.device,dtype=torch.float32)
                delta = c.servo.tool_pos()[0].cpu().numpy() - obj_pos(c,f"tin_{i}")
                c.place_offset = correction.apply(delta)

            def dest(c, height, i=i):
                return np.array([ZONE_X,Y[c.guesses[i]],height]) + c.place_offset

            def wp(label, pos, width, **kw):
                return FrankaWaypoint(f"tin_{i}_{label}", pos, kw.pop("orientation", flat), width, **kw)

            w.extend(
                [
                    wp("hover", (x, y, 0.142), 0.039, speed=0.008, tol=0.006, dwell=3, max_steps=105),
                    wp("descend", (x, y, 0.046), 0.039, speed=0.006, tol=0.004, dwell=4, max_steps=55),
                    wp("grasp", (x, y, 0.046), 0.022, dwell=18, max_steps=30),
                    wp("lift", (x, y, 0.140), 0.022, speed=0.007, dwell=5, max_steps=30),
                ]
            )
            for k, dy in enumerate((0.026, -0.026, 0.026, -0.026)):
                w.append(
                    wp(
                        f"shake_{k}",
                        (x, y + dy, 0.155),
                        0.022,
                        tol=0.006,
                        speed=0.011,
                        dwell=3,
                        max_steps=26,
                        orientation=top_down_franka(roll=math.copysign(0.12, dy), device=ctx.device),
                        on_enter=begin,
                        on_step=listen,
                        on_exit=end,
                    )
                )
            w.extend(
                [
                    wp("classify", (x,y,0.140), 0.022, on_enter=classify, dwell=8,
                       max_steps=34, ori_tol=0.075, on_exit=capture_grasp),
                    wp("align", lambda c,d=dest:d(c,.122), 0.022, speed=0.008, orientation=lambda c:c.place_rot,
                       tol=0.006, dwell=6, max_steps=95),
                    wp("place", lambda c,d=dest:d(c,.001), 0.022, orientation=lambda c:c.place_rot,
                       tol=.003, speed=.005, dwell=12, max_steps=80),
                    wp("release", lambda c,d=dest:d(c,.002), 0.039, orientation=lambda c:c.place_rot,
                       dwell=12, max_steps=18),
                    wp("retract", lambda c,d=dest:d(c,.125), 0.039, speed=0.007, dwell=6, max_steps=38,
                       on_enter=finish_retract if i == len(starts) - 1 else None),
                ]
            )
        return FrankaWaypointController(w)

    def check(c):
        contents = c.ep_spec.params.get("contents", [1, 2, 0])
        details = []
        for i, target in enumerate(contents):
            pos = obj_pos(c, f"tin_{i}")
            up = quat_up_z(obj_quat_xyzw(c, f"tin_{i}"))
            err = np.linalg.norm(pos[:2] - (ZONE_X, Y[target]))
            strokes = sum(v > 0.021 for v in c.stroke_spans[i])
            details.append(
                dict(
                    contents=CLASSES[target],
                    heard=CLASSES[c.guesses[i]] if c.guesses[i] is not None else None,
                    marker=("red", "yellow", "blue")[target],
                    placement_error_m=round(float(err), 4),
                    physical_strokes=strokes,
                    shake_base_z_range_m=np.round([np.min(np.array(c.shake_positions[i])[:,2]),
                                                   np.max(np.array(c.shake_positions[i])[:,2])],4).tolist()
                        if c.shake_positions[i] else [],
                    shake_y_half_span_mm=round(float(np.ptp(np.array(c.shake_positions[i])[:,1])*500),2)
                        if c.shake_positions[i] else 0.,
                    up_z=round(up, 3),
                    height_m=round(float(pos[2]), 4),
                    success=bool(
                        c.guesses[i] == target
                        and strokes == 4
                        and err < 0.035
                        and up > 0.93
                        and abs(pos[2]) < 0.012
                    ),
                )
            )
        return all(d["success"] for d in details), {"canisters": details}

    return BenchTaskDef(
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
            prompt="Three identical tea tins are shaken in turn. One is quiet, one makes a soft sandy shush, and one rattles with hard bead impacts.",
        ),
        camera_eye=(1.10, -0.16, 0.55),
        camera_lookat=(0.49, 0, 0.087),
        camera_fov=46.0,
        video_width=640,
        video_height=640,
    )
