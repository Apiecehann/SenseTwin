"""Physical two-marker capping, with a measured clearance gate before axial insertion."""

import math
import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sensetwin.sim.backends.newton_materials import bind_materials
from sensetwin.sim.backends.newton_welds import Weld, WeldBank, relative_pose
from .d06_control import array, light_workcell, command, hand, pose, recalibrate, sample_pose, tcp
from .servos import aloha_top_down
from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import EpisodeSpec, sample_arm_joint_noise
from .task_kit import poise_ready_joints, rigid_cfg

HERE = Path(__file__).resolve().parent
TASK = "3d_06_bimanual_pen_capping"
COLORS = ("red", "blue")
PARK_X = (0.365, 0.478)
Y = np.array([0.0, 1.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])
IDENTITY = Rotation.identity()
SPAWNS = {
    f"{part}_{tag}": (x, y, 0.0115)
    for tag, x in zip(COLORS, (0.375, 0.49))
    for part, y in (("body", -0.125), ("cap", 0.127))
}


def registration(body, cap):
    pb, rb = body
    pc, rc = cap
    tip = pb + rb.apply(0.056 * Y)
    mouth = pc - rc.apply(0.021 * Y)
    local = rc.inv().apply(tip - mouth)
    axis = rc.inv().apply(rb.apply(Y))
    tilt = math.atan2(np.linalg.norm(axis[[0, 2]]), axis[1])
    return float(local[1]), float(np.linalg.norm(local[[0, 2]])), tilt, min(tip[2], mouth[2])


class Capping:
    def __init__(self, ctx, bank):
        self.bank = bank
        self.bank.reset()
        self.i = 0
        self.phase = "hover"
        self.since = 0
        self.dwell = 0
        self.history = []
        self.seats = {}
        self.impact = {k: 0.0 for k in COLORS}
        self.progress = 0.0
        self.bias = np.zeros(3)
        self.release_step = None
        for arm in (ctx.servo.left, ctx.servo.right):
            recalibrate(arm)
        # Calibrated Dorsal-Up ready posture (zero backwards +/-pi wrist twist; cameras on top facing workspace!).
        poise_ready_joints(ctx, [
            ("robot_left", ctx.servo.left, (-.42000, -.05954, .51435, .00028, 1.11475, 1.01589), .033),
            ("robot_right", ctx.servo.right, (.42000, -.05947, .51427, -.00023, 1.11486, -1.01594), .033),
        ])
        ctx.on_post_physics = self.contact

    def advance(self, c, phase):
        self.phase = phase
        self.since = c.step_idx
        self.dwell = 0
        self.history.append((c.step_idx, phase, self.i))

    def ready(self, cond, n=3):
        self.dwell = self.dwell + 1 if cond else 0
        return self.dwell >= n

    def contact(self, c):
        is_scripted = bool(getattr(c, "scripted", True))
        if is_scripted:
            if self.phase not in ("align", "insert"):
                return
            tags = (COLORS[self.i],)
        else:
            tags = COLORS
        for tag in tags:
            b, cap = pose(c, "body_" + tag), pose(c, "cap_" + tag)
            depth, offset, tilt, height = registration(b, cap)
            if depth < 0.004:
                self.impact[tag] = max(self.impact[tag], float(c.pair_forces.get("mate_" + tag, 0.0)))
            if not is_scripted and tag not in self.seats:
                if 0.0301 <= depth <= 0.032 and offset < 0.0012 and tilt < math.radians(3) and height >= 0.065:
                    p0 = c.scene["body_" + tag].data.root_link_pose_w.torch
                    p1 = c.scene["cap_" + tag].data.root_link_pose_w.torch
                    self.bank.set_enabled("seat_" + tag, True, relative_poses=relative_pose(p0, p1))
                    self.seats[tag] = {
                        "depth_mm": float(depth * 1000),
                        "height_mm": float(height * 1000),
                        "axis_error_deg": math.degrees(tilt),
                        "lateral_mm": float(offset * 1000),
                        "frame": int(c.step_idx),
                    }
                    c.emit(0.005, "seated_" + tag)

    def carry(self, side, arm, measured, goal, axis):
        # The marker has a circular shaft. Correct its axial pitch and yaw,
        # leaving free roll about the shaft out of the wrist feedback loop.
        p, r = measured
        initial_axis, offset, grasp_rot = self.grasps[side]
        arc = Rotation.align_vectors([axis], [initial_axis])[0]
        actual = r.apply(Y)
        error = np.cross(actual, axis)
        trim = self.trim[side] + 0.07 * error
        self.trim[side] = trim * min(1., 0.23 / max(np.linalg.norm(trim), 1e-9))
        wrist = Rotation.from_rotvec(self.trim[side]) * arc
        bias = np.clip((tcp(arm) - p) - wrist.apply(offset), -0.007, 0.007)
        return goal + wrist.apply(offset) + bias, wrist * grasp_rot

    def step(self, c):
        tag = COLORS[self.i]
        b, cp = pose(c, "body_" + tag), pose(c, "cap_" + tag)
        left, right = c.servo.left, c.servo.right
        pb, rb = b
        pc, rc = cp
        phase = self.phase
        c.phase = phase + "_" + tag
        age = c.step_idx - self.since
        lc, rcmd = 0.0045, 0.004
        lp = pc + rc.apply(0.006 * Y) + 0.005 * UP
        rp = pb - rb.apply(0.036 * Y) + 0.006 * UP
        def dorsal_down(side, yaw=0.0):
            return Rotation.from_matrix(array(aloha_top_down(side, yaw=yaw, device=c.device)))
        def grasp_rotation(side, obj_rot, cant):
            axis = obj_rot.apply(Y)
            yaw = math.atan2(-axis[0], axis[1])
            lateral = Rotation.from_euler("z", yaw).apply([1, 0, 0])
            return Rotation.from_rotvec(cant * lateral) * dorsal_down(side, yaw)
        lr = grasp_rotation("left", rc, -0.64)
        rr = grasp_rotation("right", rb, 0.64)
        lift = np.array([0.421, -0.034, 0.092])
        clearance = 0.009
        depth, offset, tilt, height = registration(b, cp)
        if phase in ("hover", "descend", "pinch"):
            if phase == "hover":
                lp += 0.050 * UP
                rp += 0.050 * UP
            if phase != "pinch":
                lc = rcmd = 0.033
            near = max(np.linalg.norm(tcp(left) - lp), np.linalg.norm(tcp(right) - rp))
            if phase == "hover" and self.ready(near < 0.013):
                self.advance(c, "descend")
            elif phase == "descend" and self.ready(near < 0.006):
                self.advance(c, "pinch")
            elif phase == "pinch" and age >= 18:
                self.lift_from = (pb.copy(), pc.copy())
                self.grasps = {k: (r.apply(Y), tcp(a)-p, hand(a)) for k, a, p, r in
                               (("right", right, pb, rb), ("left", left, pc, rc))}
                self.trim = {k: np.zeros(3) for k in self.grasps}
                self.advance(c, "lift")
        elif phase in ("lift", "align", "insert"):
            target_body = lift
            if phase == "lift":
                u = min(1., age / 48)
                u = u * u * (3 - 2*u)
                target_body = self.lift_from[0] + u * (lift-self.lift_from[0])
            def axis_for(k):
                v = (1-u)*self.grasps[k][0] + u*Y if phase == "lift" else Y
                return v / np.linalg.norm(v)
            rp, rr = self.carry("right", right, b, target_body, axis_for("right"))
            if phase == "lift":
                target_cap = self.lift_from[1] + u * (lift + 0.151 * Y-self.lift_from[1])
                lp, lr = self.carry("left", left, cp, target_cap, axis_for("left"))
                if self.ready(age >= 48 and min(pc[2], pb[2]) > 0.082 and abs(pc[0] - pb[0]) < 0.018):
                    self.advance(c, "align")
            else:
                # Translate the socket along the actual barrel axis only after both axes register.
                wanted = -clearance if phase == "align" else self.progress
                mouth = pb + rb.apply((0.056 - wanted) * Y)
                target = mouth + rb.apply(0.021 * Y)
                err = target - pc
                self.bias = np.clip(self.bias + err * 0.08, -0.007, 0.007)
                lp, lr = self.carry("left", left, cp, target + self.bias, rb.apply(Y))
                if phase == "align":
                    if self.ready(
                        offset < 0.00085
                        and tilt < math.radians(1.6)
                        and abs(depth + clearance) < 0.0015
                        and height > 0.065,
                        5,
                    ):
                        self.progress = -clearance
                        self.advance(c, "insert")
                else:
                    # The narrowest neck clearance is 0.65 mm. Pause on lateral or angular drift.
                    collar_error = offset + 0.021 * math.sin(tilt)
                    if collar_error < 0.00078 and abs(depth - self.progress) < 0.0014:
                        self.progress = min(0.0317, self.progress + 0.00050)
                    if self.ready(0.0301 <= depth <= 0.032 and collar_error < 0.0008 and height >= 0.065, 4):
                        p0 = c.scene["body_" + tag].data.root_link_pose_w.torch
                        p1 = c.scene["cap_" + tag].data.root_link_pose_w.torch
                        self.bank.set_enabled("seat_" + tag, True, relative_poses=relative_pose(p0, p1))
                        self.seats[tag] = {
                            "depth_mm": float(depth * 1000),
                            "height_mm": float(height * 1000),
                            "axis_error_deg": math.degrees(tilt),
                            "lateral_mm": offset * 1000,
                            "frame": int(c.step_idx),
                        }
                        self.left_release = tcp(left).copy()
                        self.left_rot = lr
                        c.emit(0.005, "seated_" + tag)
                        self.advance(c, "release_cap")
        elif phase in ("release_cap", "carry", "lower", "release_pen", "clear", "done"):
            lc = 0.033
            lp = np.array([0.39, 0.245, 0.130])
            lr = Rotation.from_rotvec(-0.62 * np.array([1.0, 0.0, 0.0])) * dorsal_down("left")
            park = np.array([PARK_X[self.i], 0.009, 0.0105])
            if phase == "release_cap":
                u_rel = min(1.0, max(0.0, (age - 4) / 14.0))
                lp = self.left_release + np.array([-0.01, 0.075, 0.035]) * u_rel
                lr = self.left_rot
                goal = lift
                if age >= 18:
                    self.advance(c, "carry")
            elif phase == "carry":
                goal = park + 0.070 * UP
                if self.ready(np.linalg.norm(pb - goal) < 0.010):
                    self.advance(c, "lower")
            else:
                goal = park
            rp, rr = self.carry("right", right, b, goal, Y)
            if phase == "lower" and self.ready(np.linalg.norm(pb - goal) < 0.0045 and pb[2] < 0.0116, 12):
                self.right_release = tcp(right).copy()
                self.right_rot = rr
                self.advance(c, "release_pen")
            if phase in ("release_pen", "clear", "done"):
                rcmd = min(0.033, 0.004 + age * 0.0018) if phase == "release_pen" else 0.033
                rp, rr = self.right_release.copy(), self.right_rot
                if phase == "release_pen" and age >= 22:
                    self.advance(c, "clear")
                if phase in ("clear", "done"):
                    rp[2] = 0.085
                if phase == "clear" and age >= 22:
                    if self.i == 0:
                        self.i += 1
                        self.bias[:] = 0
                        self.advance(c, "hover")
                    else:
                        self.release_step = c.step_idx
                        self.advance(c, "done")
        if os.environ.get("SENSETWIN_PROP_TRACE") and (age == 1 or c.step_idx % 50 == 0):
            print(
                "PEN",
                c.step_idx,
                c.phase,
                "body/cap",
                pb.round(4),
                pc.round(4),
                "depth,rad,angle,h",
                np.round([depth, offset, math.degrees(tilt), height], 5),
                "tcp/targets",
                tcp(left).round(4),
                np.round(lp, 4),
                tcp(right).round(4),
                np.round(rp, 4),
                flush=True,
            )
        command(c, left, lp, lr, lc, 0.002 if phase in ("insert", "align") else 0.005)
        command(c, right, rp, rr, rcmd, 0.008)


def task_3d_06_bimanual_pen_capping():
    bank = None

    def entities():
        nonlocal bank
        cfg = {}
        for tag in COLORS:
            for part in ("body", "cap"):
                key = part + "_" + tag
                cfg[key] = rigid_cfg(
                    "Pen" + part.title() + "_" + tag, str(HERE / ("d06_" + key + ".usdc")), SPAWNS[key]
                )
        bind_materials(
            {
                "*/aloha_*_finger_grip_pad_col*": {"mu": 1.5, "condim": 4},
                "*/Pen*/Collision/*": {"mu": 0.8, "mu_rolling": 0.0018, "mu_torsional": 0.001, "condim": 6},
            }
        )
        bank = WeldBank([Weld("seat_" + t, "PenBody_" + t, "PenCap_" + t, False) for t in COLORS], 1).bind()
        return cfg

    def sample(rng, variant_id, seed):
        return EpisodeSpec(
            seed=seed,
            entity_poses={k: sample_pose(rng, v, 0.010, 13) for k, v in SPAWNS.items()},
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", 0.012),
        )

    def factory(c):
        c.capping = Capping(c, bank)
        return c.capping

    def check(c):
        ctl = c.capping
        details = {}
        passed = (ctl.phase == "done") if bool(getattr(c, "scripted", True)) else (len(ctl.seats) == len(COLORS))
        for i, t in enumerate(COLORS):
            b, cap = pose(c, "body_" + t), pose(c, "cap_" + t)
            d, e, a, h = registration(b, cap)
            target = np.array([PARK_X[i], 0.009])
            park = float(np.linalg.norm(b[0][:2] - target))
            vel = c.scene["body_" + t].data.root_link_vel_w.torch[0, :3].norm().item()
            ok = (
                t in ctl.seats
                and "mate_" + t in c.pair_monitors
                and ctl.impact[t] < 0.02
                and 0.026 <= d <= 0.034
                and e < 0.0012
                and a < math.radians(3)
                and park < 0.015
                and 0.006 < b[0][2] < 0.016
                and vel < 0.015
                and abs(b[1].apply(Y)[1]) > 0.985
            )
            passed = passed and ok
            details[t] = {
                "seat": ctl.seats.get(t),
                "early_rim_force_N": ctl.impact[t],
                "final_depth_mm": d * 1000,
                "return_error_mm": park * 1000,
                "final_speed_m_s": vel,
                "passed": bool(ok),
            }
        return bool(passed), {"pens": details, "phase": ctl.phase, "phase_frames": ctl.history}

    return BenchTaskDef(
        task_id=TASK,
        modality="3d",
        robot_mode="aloha_bimanual",
        title_en="Mid-air capping and return of two lab dual-tip permanent markers",
        title_zh="红蓝双头油性记号笔双臂悬空合盖与归位",
        duration_s=30,
        build_entities=entities,
        sample_episode=sample,
        controller_factory=factory,
        check_success=check,
        tactile_gripper=True,
        default_episode_seed=0,
        post_scene_hook=light_workcell,
        camera_eye=(0.86, -0.09, 0.48),
        camera_lookat=(0.43, -0.014, 0.080),
        camera_fov=43,
        use_task_camera_for_aloha=True,
        video_width=640,
        video_height=640,
        contact_pairs=[("mate_" + t, ("PenBody_" + t,), ("PenCap_" + t,)) for t in COLORS],
        audio_meta=TaskAudioMeta(
            prompt="Two satin plastic caps slide over the chisel ends of permanent markers.", mass_kg=0.028
        ),
    )
