"""Fold both passive temples against a braced frame, then pinch the nasal rims and place the frame."""

from functools import lru_cache
from pathlib import Path
import math
import os
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics
from scipy.spatial.transform import Rotation
from sensetwin.sim.backends import ArticulationCfg, UsdFileCfg, ImplicitActuatorCfg
from sensetwin.sim.backends.newton_materials import bind_materials
from .d06_control import array, command, down, hand, light_workcell, pose, recalibrate, sample_pose, tcp
from .servos import aloha_top_down
from .d07_glasses_assets import HINGES
from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import EpisodeSpec, sample_arm_joint_noise
from .task_kit import poise_ready_joints, rigid_cfg

HERE = Path(__file__).resolve().parent
TASK = "3d_07_bimanual_fold_glasses"
START = (0.404, -0.046, 0.0033)
UPRIGHT = Rotation.identity()
CASE = (0.459, 0.149, 0)
UP = np.array([0.0, 0.0, 1.0])


@lru_cache(maxsize=1)
def collision_surfaces():
    stage = Usd.Stage.Open(str(HERE / "d07_glasses.usdc"))
    vertices = {}
    for name in ("Frame", "LeftTemple", "RightTemple"):
        parent = stage.GetPrimAtPath("/Glasses/" + name + "/Collision")
        vertices[name] = np.vstack(
            [
                np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get())
                for p in parent.GetChildren()
                if p.HasAPI(UsdPhysics.CollisionAPI)
            ]
        )
    stage = Usd.Stage.Open(str(HERE / "d07_case.usdc"))
    walls = []
    for i in range(16):
        m = UsdGeom.Mesh.Get(stage, f"/GlassesCase/Collision/Wall_{i:02}")
        pts = np.asarray(m.GetPointsAttr().Get())[:4, :2]
        # Each wall authoring quad stores its inner edge as vertices 2 and 3.
        a, b = pts[2:4]
        n = np.array([b[1] - a[1], a[0] - b[0]])
        n /= np.linalg.norm(n)
        if a @ n < 0:
            n = -n
        walls.append((n, float(a @ n)))
    return vertices, walls


def light_glasses(stage):
    light_workcell(stage)
    # A slim rear softbox reflects in the horizontal corner hardware and lens crowns.
    rim = UsdLux.RectLight.Get(stage, "/World/envs/env_0/Aloha2Workcell/Light_RimSpec")
    rim.GetWidthAttr().Set(0.46)
    rim.GetHeightAttr().Set(0.12)
    rim.GetIntensityAttr().Set(1250)
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.075, 0.015, 0.51), Gf.Vec3d(*START), Gf.Vec3d(0, 0, 1))
    rim.GetOrderedXformOps()[0].Set(view.GetInverse())
    stage.GetPrimAtPath("/World").CreateAttribute("osl:rtx:transmissionBounces", Sdf.ValueTypeNames.Int).Set(6)


class Folding:
    def __init__(self, c):
        self.art = c.scene["glasses"]
        self.links = {k: list(self.art.body_names).index(k) for k in ("Frame", "LeftTemple", "RightTemple")}
        self.joints = {k: list(self.art.joint_names).index("Hinge" + k) for k in ("Left", "Right")}
        # Restore both passive hinges on reuse of a scene by the dataset collector.
        self.art.write_joint_state_to_sim(self.art.data.default_joint_pos, self.art.data.default_joint_vel)
        for arm in (c.servo.left, c.servo.right):
            recalibrate(arm)
        # Fixed clear approach stations at z=143 mm, outside the upright temple tips.
        poise_ready_joints(c, [
            ("robot_left", c.servo.left, (-.492055, .102588, .212446, 0., 1.255762, -.692055), .032),
            ("robot_right", c.servo.right, (.328373, -.218445, .581025, 0., 1.208217, 1.899169), .032),
        ])
        self.phase = "approach"
        self.active = "Right"
        self.age = 0
        self.dwell = 0
        self.history = []
        self.folded = {}
        self.lifted = False
        self.release_frame = None
        self.anchor = None
        self.max_height = 0.0
        self.bias = np.zeros(3)
        self.pick_x = 0.0
        c.on_post_physics = self.observe_physical

    def observe_physical(self, c):
        if bool(getattr(c, "scripted", True)):
            return
        p, _ = self.link("Frame")
        self.max_height = max(self.max_height, float(p[2]))
        if float(p[2]) > 0.045:
            self.lifted = True
        for side in ("Right", "Left"):
            ang = self.angle(side)
            if 84.0 <= ang <= 93.0 and side not in self.folded:
                self.folded[side] = {"frame": int(c.step_idx), "angle_deg": round(float(ang), 2)}
        if len(self.folded) == 2 and float(p[2]) < 0.036:
            lt = tcp(c.servo.left)
            rt = tcp(c.servo.right)
            if min(float(np.linalg.norm(lt - p)), float(np.linalg.norm(rt - p))) > 0.075:
                if self.release_frame is None:
                    self.release_frame = int(c.step_idx)

    def link(self, name):
        row = array(self.art.data.body_link_pose_w.torch[0, self.links[name]])
        return row[:3], Rotation.from_quat(row[3:])

    def angle(self, side):
        sign = 1 if side == "Left" else -1
        return sign * math.degrees(self.art.data.joint_pos.torch[0, self.joints[side]].item())

    def set_phase(self, c, phase):
        self.phase = phase
        self.age = 0
        self.dwell = 0
        self.history.append((int(c.step_idx), phase, self.active))

    def near(self, cond, n=3):
        self.dwell = self.dwell + 1 if cond else 0
        return self.dwell >= n

    def step(self, c):
        self.age += 1
        frame = self.link("Frame")
        p, r = frame
        pc, rc = pose(c, "case")
        la, ra = c.servo.left, c.servo.right
        arms = {"Left": la, "Right": ra}
        side = self.active
        other = "Right" if side == "Left" else "Left"
        sign = 1 if side == "Left" else -1
        phase = self.phase
        c.phase = phase + "_" + side
        yaxis = r.apply([0, 1, 0])
        yaw = math.atan2(-yaxis[0], yaxis[1])
        if not hasattr(self, "init_yaw"):
            self.init_yaw = float(yaw)

        def world(pt):
            return p + r.apply(pt)

        def advance(ok, to, n=3):
            if self.near(ok, n):
                self.set_phase(c, to)

        def close_to(k, pos, tol):
            return np.linalg.norm(tcp(arms[k]) - pos) < tol

        def capture(k):
            return r.inv().apply(tcp(arms[k]) - p), r.inv() * hand(arms[k])

        def carry(grasp, target, rotation):
            xyz, q = grasp
            return target + rotation.apply(xyz) + np.clip(0.18 * (target - p), -0.0015, 0.0015), rotation * q

        rot = {k: down(c, k.lower(), yaw if phase in ("approach", "swap", "brace", "brace_grip", "temple_hover", "temple_down", "temple_grip", "fold", "unpinch", "withdraw") else 0.0) for k in arms}
        grip = {k: 0.032 for k in arms}
        points = {"Left": np.array([0.39, 0.061, 0.143]), "Right": np.array([0.40, -0.23, 0.135])}
        flat_y = Rotation.from_euler("z", yaw)
        if phase in (
            "approach",
            "brace",
            "brace_grip",
            "temple_hover",
            "temple_down",
            "temple_grip",
            "fold",
            "unpinch",
            "withdraw",
            "swap",
        ):
            # While temples stand 150 mm upright at x=-18.5 mm, keep D435 camera in front (+X_frame, 11 cm clear of temples!)
            # and clamp across the OUTER lower-rim span (y = +/-7.2 mm outer nasal keyhole notch <-> y = +/-67.6 mm outer temporal rim at x=+15 mm; 0 lens contact!):
            y_brace_yaw = yaw + (math.pi * 0.5 if other == "Left" else -math.pi * 0.5)
            rot[other] = Rotation.from_matrix(array(aloha_top_down(other.lower(), yaw=y_brace_yaw, pitch=0.55, device=c.device)))
            lean = (.58, -.24, 0) if side == "Right" else (-.58, -.24, 0)
            camera_yaw = yaw
            rot[side] = Rotation.from_rotvec(flat_y.apply(lean)) * down(c, side.lower(), camera_yaw)
            holder = world([0.015, 0.0374, 0.0] if side == "Right" else [0.015, -0.0374, 0.0])
            holder[2] = 0.0102
            if phase in ("approach", "swap"):
                grip[other] = 0.041
                points[other] = holder + flat_y.apply([0.035, 0.0, 0.058])
                points[side] = world([.005, sign * .118, .135])
                advance(all(close_to(k, points[k], 0.014) for k in arms), "brace")
            else:
                points[other] = holder if phase in ("brace", "brace_grip") else self.anchor
                grip[other] = 0.041 if phase == "brace" else 0.0195
                radial = 0.042

                def drive_point(degrees):
                    a = math.radians(degrees)
                    v = np.array([0, -sign * math.sin(a), math.cos(a)])
                    outside = np.array([0, sign * math.cos(a), math.sin(a)])
                    hinge = np.asarray(HINGES[side]) * 0.001
                    return world(hinge + [0.012, 0, 0.002] + radial * v + 0.012 * outside)

                stem = drive_point(self.angle(side))
                points[side] = world([.005, sign * .118, .135])
                if phase == "brace":
                    # Approach the curved brow from in front of the frame, below
                    # the two upright ear hooks, before loading the rim.
                    if self.age == 1:
                        self.brace_point = holder.copy()
                    holder = self.brace_point
                    entry = min(1.0, self.age/18)
                    slide = min(1.0, max(0, self.age-19)/22)
                    lower = min(1.0, max(0, self.age-42)/15)
                    u_sl = min(1.0, self.age / 16.0)
                    u_desc = min(1.0, max(0.0, (self.age - 12) / 26.0))
                    points[other] = holder + flat_y.apply([0.035 * (1.0 - u_sl * u_sl * (3.0 - 2.0 * u_sl)), 0.0, 0.058 * (1.0 - u_desc * u_desc * (3.0 - 2.0 * u_desc))])
                    advance(self.age >= 40 and close_to(other, holder, 0.008), "brace_grip")
                elif phase == "brace_grip":
                    points[other] = self.brace_point
                    if self.age >= 14:
                        self.anchor = self.brace_point.copy()
                        self.start_angle = self.angle(side)
                        self.set_phase(c, "temple_hover")
                elif phase == "temple_hover":
                    points[side] = world([-0.018, sign * 0.098, 0.142])
                    grip[side] = 0.001
                    advance(close_to(side, points[side], 0.011), "temple_down")
                elif phase in ("temple_down", "temple_grip"):
                    stem_target = drive_point(min(self.angle(side), 10.0)) if phase == "temple_down" else stem
                    points[side] = stem_target + (
                        0.034 * sign * flat_y.apply([0, 1, 0]) if phase == "temple_down" else 0.0
                    )
                    grip[side] = 0.001
                    if self.angle(side) >= 85.0:
                        self.folded[side] = {
                            "start_deg": self.start_angle,
                            "degrees": self.angle(side),
                            "frame": int(c.step_idx),
                        }
                        self.clear_from = tcp(arms[side]).copy()
                        self.set_phase(c, "unpinch")
                    elif phase == "temple_down":
                        if self.near(close_to(side, points[side], 0.016)):
                            self.set_phase(c, "temple_grip")
                    else:
                        grip[side] = 0.001
                        if self.age >= 14:
                            self.fold_ref = self.angle(side)

                            self.set_phase(c, "fold")
                elif phase == "fold":
                    grip[side] = 0.001
                    angle = self.angle(side)
                    self.fold_ref = min(96, angle + 12, self.fold_ref + 1.2)
                    points[side] = drive_point(self.fold_ref)
                    if self.near(angle >= 85 and angle - min(self.start_angle, 15.0) >= 65, 5):
                        self.folded[side] = {
                            "start_deg": self.start_angle,
                            "degrees": angle,
                            "frame": int(c.step_idx),
                        }
                        self.clear_from = tcp(arms[side]).copy()
                        self.set_phase(c, "unpinch")
                else:
                    points[side] = self.clear_from.copy()
                    grip[side] = 0.009
                    if phase == "unpinch" and self.age >= 12:
                        self.set_phase(c, "withdraw")
                    if phase == "withdraw":
                        if side == "Left":
                            points[side] = self.clear_from + np.array([-0.002, 0.056, 0.138])
                        else:
                            points[side] += 0.045 * UP + flat_y.apply([0, sign * .065, 0])
                        if self.near(close_to(side, points[side], 0.012)):
                            if side == "Right":
                                self.swap_anchor = tcp(la)
                                self.swap_left_rot = hand(la)
                                self.swap_right = tcp(ra)
                                self.swap_right_rot = hand(ra)
                                self.set_phase(c, "release_brace")
                            else:
                                self.unbrace_point = tcp(ra).copy() + 0.055 * UP
                                self.unbrace_rotation = hand(ra)
                                self.set_phase(c, "unbrace")
        elif phase == "release_brace":
            points["Left"] = self.swap_anchor + UP * (0.108 * min(1.0, max(0, self.age - 12) / 20))
            points["Right"] = self.swap_right
            rot["Left"], rot["Right"] = self.swap_left_rot, self.swap_right_rot
            # Open outer-frame brace jaws cleanly during the first 12 frames before lifting vertically.
            grip["Left"], grip["Right"] = 0.041, 0.012
            if self.age >= 35 and close_to("Left", points["Left"], 0.008):
                self.active = "Left"
                self.set_phase(c, "swap")
        elif phase == "unbrace":
            u_ub = min(1.0, max(0, self.age - 10) / 22.0)
            points["Right"] = (self.unbrace_point - 0.055 * UP) + (0.055 * u_ub) * UP + np.array([0.0, -0.070 * u_ub, 0.0])
            rot["Right"] = self.unbrace_rotation
            grip["Right"] = 0.041
            points["Left"] = np.array([0.434, 0.052, 0.166])
            mid_yaw = yaw + math.pi * (1.0 - 0.55 * min(1.0, self.age / 24.0))
            rot["Left"] = Rotation.from_matrix(array(aloha_top_down("left", yaw=mid_yaw, device=c.device)))
            grip["Left"] = 0.0285
            advance(self.age >= 26 and close_to("Right", points["Right"], 0.016), "pick_hover")
        elif phase in ("pick_hover", "pick_down", "pick_grip", "lift"):
            pick_y = 0.0382 + self.pick_x
            points["Left"] = world([0.0, pick_y, 0.0107])
            ph_yaw = yaw + (math.pi * 0.45 * (1.0 - min(1.0, self.age / 28.0)) if phase == "pick_hover" else 0.0)
            rot["Left"] = Rotation.from_matrix(array(aloha_top_down("left", yaw=ph_yaw, device=c.device)))
            grip["Left"] = 0.0285
            if phase == "pick_hover":
                points["Left"] += 0.072 * UP
                advance(
                    close_to("Left", points["Left"], 0.008)
                    and (rot["Left"].inv() * hand(la)).magnitude() < 0.16,
                    "pick_down",
                    4,
                )
            elif phase == "pick_down":
                error = tcp(la) - points["Left"]
                if self.near(abs(error[2]) < 0.0020 and np.linalg.norm(error[:2]) < 0.0042):
                    self.grip_center = world([0.0, pick_y, 0.0106])
                    self.grip_rotation = rot["Left"]
                    self.set_phase(c, "pick_grip")
                elif self.age >= 92:
                    self.pick_x = 0.0020 if self.pick_x == 0.0 else 0.0
                    self.set_phase(c, "pick_hover")
            elif phase == "pick_grip":
                points["Left"], rot["Left"] = self.grip_center, self.grip_rotation
                grip["Left"] = 0.0215
                if self.age >= 36:
                    self.left_grasp = capture("Left")
                    self.lift_start = p.copy()
                    self.station = p.copy()
                    self.station[2] = 0.148
                    self.flat = Rotation.from_euler("z", yaw)
                    self.set_phase(c, "lift")
            else:
                grip["Left"] = 0.0215
                u = min(1., self.age / 68)
                goal = self.lift_start + (self.station - self.lift_start) * (u*u*(3-2*u))
                points["Left"], rot["Left"] = carry(self.left_grasp, goal, self.flat)
                if self.age >= 56 and p[2] < 0.014 and tcp(la)[2] > p[2] + 0.045:
                    self.pick_x = .003 if self.pick_x == 0.0 else 0.0
                    self.set_phase(c, "pick_hover")
                elif self.near(self.age >= 75 and p[2] > self.station[2] - 0.012 and np.linalg.norm(p - self.station) < 0.022):
                    self.lifted = True
                    self.carry_start = p.copy()
                    self.carry_rot = r
                    self.carry_trim = Rotation.identity()
                    self.left_grasp = capture("Left")
                    self.set_phase(c, "over_case")
        elif phase in ("over_case", "lower"):
            grip["Left"] = 0.0215
            place_ori = rc
            goal_base = pc + rc.apply([0.0010, -0.0005, 0.0])
            delta = rc.inv().apply(p - goal_base)
            rot_err_now = (place_ori.inv() * r).magnitude()
            if (
                phase == "lower"
                and abs(delta[0]) < (0.0050 if delta[2] > 0.052 else 0.0038)
                and abs(delta[1]) < (0.0035 if delta[2] > 0.052 else 0.0022)
                and rot_err_now < (0.11 if delta[2] > 0.052 else 0.075)
                and abs(delta[2] - self.lower_z) < 0.016
            ):
                self.lower_z = max(0.0118, self.lower_z - (0.0015 if delta[2] < 0.034 else 0.0028))
            h = self.station[2] if phase == "over_case" else self.lower_z
            target = goal_base + np.array([0.0, 0.0, h])
            orientation = place_ori
            if phase == "over_case":
                u = min(1., self.age / 110)
                u = u*u*(3-2*u)
                target = self.carry_start + u * (target - self.carry_start)
                # Align with the opening in X before the leading temple passes the upright lid.
                along = min(1., self.age / 28)
                across = min(1., max(0., self.age - 34) / 80)
                along = along * along * (3 - 2 * along)
                across = across * across * (3 - 2 * across)
                target[0] = self.carry_start[0] + along * (goal_base[0] - self.carry_start[0])
                target[1] = self.carry_start[1] + across * (goal_base[1] - self.carry_start[1])
                orientation = Rotation.from_rotvec(u * (place_ori * self.carry_rot.inv()).as_rotvec()) * self.carry_rot
            if np.linalg.norm(target - p) < 0.024 and (phase == "lower" or self.age >= 92):
                self.bias = np.clip(self.bias + 0.075 * (target - p), [-0.020, -0.020, -0.006], [0.020, 0.020, 0.004])
            points["Left"], rot["Left"] = carry(self.left_grasp, target, orientation)
            # Correct the small gravity-induced rotation before seating the frame.
            error = (orientation * r.inv()).as_rotvec()
            trim = self.carry_trim.as_rotvec() + np.clip(0.065 * error, -0.003, 0.003)
            self.carry_trim = Rotation.from_rotvec(trim * min(1.0, 0.18 / max(1e-8, np.linalg.norm(trim))))
            rot["Left"] = self.carry_trim * rot["Left"]
            points["Left"] += self.bias

            delta = rc.inv().apply(p - goal_base)
            rot_err = (place_ori.inv() * r).magnitude()
            if phase == "over_case" and self.near(
                abs(delta[0]) < 0.0028 and abs(delta[1]) < 0.0018 and abs(delta[2] - h) < 0.012 and rot_err < 0.065, 4
            ):
                self.bias[:] = 0
                self.carry_trim = Rotation.identity()
                self.left_grasp = capture("Left")
                self.lower_z = float(delta[2])
                self.set_phase(c, "lower")
            if phase == "lower" and self.near(
                abs(delta[0]) < 0.0045 and abs(delta[1]) < 0.0032 and delta[2] < 0.0148 and rot_err < 0.14, 5
            ):
                self.release_left = points["Left"].copy()
                self.release_rotation = rot["Left"]
                self.release_frame = int(c.step_idx)
                self.set_phase(c, "release")
        else:
            points["Left"] = self.release_left.copy()
            rot["Left"] = self.release_rotation
            if phase == "release":
                grip["Left"] = min(0.0244, 0.0215 + 0.00024 * self.age)
            else:
                grip["Left"] = 0.0244
            if phase == "release" and self.age >= 28:
                self.set_phase(c, "retract")
            if phase in ("retract", "done"):
                points["Left"] += (min(0.105, 0.0024 * self.age) if phase == "retract" else 0.105) * UP
            if phase == "retract" and self.age >= 56 and self.near(close_to("Left", points["Left"], 0.018)):
                self.set_phase(c, "done")
        self.max_height = max(self.max_height, float(p[2]))
        if os.environ.get("SENSETWIN_PROP_TRACE") and (
            self.age == 1
            or c.step_idx % 50 == 0
            or (phase in ("lower", "release", "retract") and p[2] < 0.055 and self.age % 8 == 0)
        ):
            print(
                "FOLD",
                c.step_idx,
                c.phase,
                p.round(4),
                [round(self.angle(k), 2) for k in ("Right", "Left")],
                "frame_rpy",
                r.as_euler("xyz", degrees=True).round(1),
                "tcp/targets",
                [(tcp(arms[k]).round(4).tolist(), np.round(points[k], 4).tolist()) for k in arms],
                flush=True,
            )
            if phase in ("lower", "release", "retract") and p[2] < 0.055 and hasattr(c, "pair_monitors"):
                monitor = c.pair_monitors.get("velvet_contact")
                if monitor is not None:
                    manager = monitor.manager
                    contacts = manager.get_contacts()
                    count = min(int(contacts.rigid_contact_count.numpy()[0]), contacts.rigid_contact_max)
                    labels = manager.get_model().shape_label
                    bodies = zip(
                        contacts.rigid_contact_shape0.numpy()[:count],
                        contacts.rigid_contact_shape1.numpy()[:count],
                    )
                    forces = np.linalg.norm(contacts.force.numpy()[:count, :3], axis=1)
                    items = [
                        (round(float(f), 3), labels[a].split("/")[-1], labels[b].split("/")[-1])
                        for (a, b), f in zip(bodies, forces)
                        if min(a, b) >= 0
                        and f > 0.01
                        and ("/Glasses/" in labels[a] or "/Glasses/" in labels[b])
                    ]
                    print("FOLD_CONTACT", c.step_idx, sorted(items, reverse=True)[:8], flush=True)
        if phase in ("approach", "swap", "pick_hover"):
            if getattr(self, "blend_phase", None) != (phase, side):
                self.blend_phase = phase, side
                self.blend_start = c.step_idx
                self.blend_poses = {k: (tcp(a), hand(a)) for k, a in arms.items()}
            u = min(1.0, (c.step_idx - self.blend_start) / 48)
            u = u * u * (3 - 2 * u)
            for k, (p0, r0) in self.blend_poses.items():
                points[k] = p0 + u * (points[k] - p0)
                if not (phase == "pick_hover" and k == "Left"):
                    rot[k] = Rotation.from_rotvec(u * (rot[k] * r0.inv()).as_rotvec()) * r0
        else:
            self.blend_phase = None
        for k, arm in arms.items():
            speed = 0.004 if phase in ("fold", "lift", "lower", "over_case", "pick_down") else 0.008
            command(c, arm, points[k], rot[k], grip[k], speed)


def task_3d_07_bimanual_fold_glasses():
    def entities():
        bind_materials(
            {
                "*/aloha_*_finger_grip_pad_col*": {
                    "mu": 1.95,
                    "mu_torsional": 0.014,
                    "condim": 4,
                    "priority": 1,
                },
                "*/GlassesCase/Collision/Floor*": {
                    "mu": 0.95,
                    "condim": 3,
                },
            }
        )
        return {
            "glasses": ArticulationCfg(
                prim_path="{ENV_REGEX_NS}/Glasses",
                spawn=UsdFileCfg(usd_path=str(HERE / "d07_glasses.usdc")),
                init_state=ArticulationCfg.InitialStateCfg(pos=START, rot=tuple(UPRIGHT.as_quat())),
                actuators={
                    "hinges": ImplicitActuatorCfg(
                        joint_names_expr=["Hinge.*"], stiffness=0.0, damping=0.0016, friction=0.0062
                    )
                },
            ),
            "case": rigid_cfg("GlassesCase", str(HERE / "d07_case.usdc"), CASE, kinematic=True),
        }

    def sample(rng, variant_id, seed):
        start = sample_pose(rng, START, 0.008, 7)
        upright = (Rotation.from_quat(start[3:]) * UPRIGHT).as_quat()
        return EpisodeSpec(
            seed=seed,
            entity_poses={
                "glasses": tuple(start[:3]) + tuple(upright),
                "case": sample_pose(rng, CASE, 0.008, 5),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", 0.012),
        )

    def factory(c):
        c.folding = Folding(c)
        return c.folding

    def check(c):
        ctl = c.folding
        pc, rc = pose(c, "case")
        vertices, walls = collision_surfaces()
        clouds = []
        for name, pts in vertices.items():
            p, r = ctl.link(name)
            clouds.append(rc.inv().apply(p + r.apply(pts) - pc))
        cloud = np.vstack(clouds)
        clearance = min(d - np.max(cloud[:, :2] @ n) for n, d in walls)
        zmin, zmax = np.min(cloud[:, 2]), np.max(cloud[:, 2])
        a = {k: ctl.angle(k) for k in ("Right", "Left")}
        speed = float(ctl.art.data.root_link_vel_w.torch[0, :3].norm().item())
        passed = (
            (ctl.phase == "done" if bool(getattr(c, "scripted", True)) else True)
            and ctl.lifted
            and len(ctl.folded) == 2
            and all(84 <= v <= 93 for v in a.values())
            and clearance >= -0.00035
            and zmin >= 0.0033
            and zmax <= 0.036
            and ctl.release_frame is not None
            and c.step_idx - ctl.release_frame >= 20
            and speed < 0.012
        )
        return bool(passed), {
            "hinges_deg": a,
            "fold_events": ctl.folded,
            "phase": ctl.phase,
            "phase_frames": ctl.history,
            "lift_height_mm": ctl.max_height * 1000,
            "release_frame": ctl.release_frame,
            "minimum_wall_clearance_mm": float(clearance * 1000),
            "vertical_extent_mm": [float(zmin * 1000), float(zmax * 1000)],
            "final_speed_m_s": speed,
        }

    return BenchTaskDef(
        task_id=TASK,
        modality="3d",
        robot_mode="aloha_bimanual",
        title_en="Fold DuoFeiJie TR81012 glasses into the open 2020 linen case",
        title_zh="折合多菲杰粗框眼镜并装入灰麻布眼镜盒",
        duration_s=62,
        build_entities=entities,
        sample_episode=sample,
        controller_factory=factory,
        check_success=check,
        tactile_gripper=True,
        default_episode_seed=0,
        post_scene_hook=light_glasses,
        camera_eye=(0.82, -0.065, 0.51),
        camera_lookat=(0.422, 0.046, 0.075),
        camera_fov=43,
        use_task_camera_for_aloha=True,
        video_width=640,
        video_height=640,
        audio_meta=TaskAudioMeta(
            prompt="Two matte TR90 temples fold and the frame rests in a velvet-lined linen case.",
            mass_kg=0.029,
        ),
        contact_pairs=[
            ("velvet_contact", ("/Glasses/",), ("GlassesCase",)),
        ],
    )
