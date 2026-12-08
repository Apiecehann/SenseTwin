"""FR3/XenseWS tabletop pick, upright turn and insertion of a three-bloom rose."""

from __future__ import annotations

import math
import os

import numpy as np
import torch
import warp as wp
from scipy.spatial.transform import Rotation

from sensetwin.sim.deps.newton_materials import bind_materials

from .d05_flower_assets import CARRY_LOCAL, FEATURES, GRASP_LOCAL, MOUTH_Z, assets, grasp_section
from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import EpisodeSpec
from .task_kit import obj_pos, obj_quat_xyzw, rigid_cfg

VASE = np.array([0.465, 0.102, 0.0])
START = np.array([0.445, -0.245, 0.0024])
REST_NORMAL = np.array([.8770, .3645, -.3132])
CERAMIC_FRICTION = 0.66
UP = np.array([0.0, 0.0, 1.0])


def rose_pose(yaw):
    vertical = -REST_NORMAL / np.linalg.norm(REST_NORMAL)
    along = UP - vertical * vertical[2]
    along /= np.linalg.norm(along)
    return Rotation.from_euler("z", yaw) * Rotation.from_matrix(
        np.stack((along, np.cross(vertical, along), vertical))
    )


def entities():
    bind_materials({
        # The tactile pad has priority over the stem in MuJoCo's contact mixing.
        # Finite-patch torsion on the silicone prevents rolling under bloom weight.
        "*/gripper/*/*_pad/*_pad[12]": {
            "condim": 6, "mu": 1.0, "mu_torsional": .005, "mu_rolling": .0005,
        },
        "*/TamanRose/Collision/Stem*": {
            "condim": 6, "mu_torsional": .0022, "mu_rolling": .00025,
        },
        "*/BisqueVase/Collision/*": {"mu": CERAMIC_FRICTION, "priority": 1},
    })
    rose, vase = assets()
    return {
        "rose": rigid_cfg(
            "TamanRose",
            rose,
            tuple(START),
            tuple(rose_pose(np.pi / 2).as_quat()),
            linear_damping=0.025,
            angular_damping=0.005,
        ),
        "vase": rigid_cfg("BisqueVase", vase, tuple(VASE), kinematic=True),
    }


def sample(rng, variant, seed):
    pos = START.copy()
    pos[:2] += rng.uniform(-0.013, 0.013, 2)
    yaw = np.pi / 2 + rng.uniform(-0.11, 0.11)
    return EpisodeSpec(
        seed, variant, entity_poses={"rose": (*pos, *rose_pose(yaw).as_quat())}
    )


def configure_jaws(ctx):
    solver = ctx.sim.physics_manager._solver
    model = solver.mj_model
    # A parallel-jaw pinch on this 4 mm shaft needs preload at closure.
    # Only change the two Robotiq driver position actuators for this scene.
    motors = [i for i in range(model.nu)
              if model.joint(int(model.actuator_trnid[i, 0])).name.endswith("_driver_joint")]
    if len(motors) != 2:
        raise RuntimeError(f"Expected two Robotiq driver actuators, found {motors}")
    for attr, index, value in (("actuator_gainprm",0,32.), ("actuator_biasprm",1,-32.),
                               ("actuator_biasprm",2,-1.4)):
        getattr(model,attr)[motors,index] = value
        wp.to_torch(getattr(solver.mjw_model,attr))[...,motors,index] = value


class Contacts:
    """Classify actual MuJoCo-Warp contacts after every 240 Hz simulation step."""

    def __init__(self, ctx):
        configure_jaws(ctx)
        solver = ctx.sim.physics_manager._solver
        model = solver.mj_model
        self.data = solver.mjw_data
        names = [model.geom(i).name or "" for i in range(model.ngeom)]

        def match(pattern):
            result = {i for i, n in enumerate(names) if pattern in n}
            if not result:
                raise RuntimeError(
                    f"Missing compiled collision geometry {pattern}: {names}"
                )
            return result

        self.stem = match("/TamanRose/Collision/Stem")
        self.heads = [match(f"/TamanRose/Collision/Bloom{i}") for i in range(3)]
        self.rose = match("/TamanRose/Collision/")
        self.foliage = self.rose - self.stem
        self.walls = match("/BisqueVase/Collision/Wall")
        foot = match("/BisqueVase/Collision/Foot")
        self.robot = match("/Robot/")
        self.table = match("/Table")
        self.pads = [match(f"/{side}_pad/{side}_pad") for side in ("left", "right")]
        self.grasp_surfaces = self.robot
        assert len(self.rose) == len(FEATURES) + 3 and len(self.walls) == 24 and len(foot) == 1
        self.scrapes = self.strikes = self.hand_vase = self.retract_contacts = 0
        self.support = set()
        self.pinch_ticks = 0
        self.last_support = set()
        self.rest_foliage_ticks = 0
        self.rest_stem_ticks = 0
        self.leaves = match("/TamanRose/Collision/Leaf")
        self.leaf_ticks = 0
        self.twig_ticks = 0
        self.settle_wall_ticks = 0
        self.open_leaf_ticks = 0
        self.robot_rose_last = None
        self.grip_contact = False
        self.geom = wp.to_torch(self.data.contact.geom)
        self.dist = wp.to_torch(self.data.contact.dist)

    def pairs(self):
        count = int(self.data.nacon.numpy()[0])
        if count >= self.data.naconmax:
            raise RuntimeError("D05 contact buffer exhausted")
        pairs = self.geom[:count].cpu().numpy()
        dist = self.dist[:count].cpu().numpy()
        return pairs[dist <= 0]

    def read(self, ctx, t):
        pairs = self.pairs()

        def touch(one, two):
            return any(
                (a in one and b in two) or (b in one and a in two) for a, b in pairs
            )

        if touch(self.grasp_surfaces, self.table):
            self.scrapes += 1
        if ctx.phase in ("retract", "settle") and touch(self.robot, self.rose):
            self.retract_contacts += 1
        if ctx.phase in ("align", "insert") and touch(self.rose, self.walls):
            self.strikes += 1
        if touch(self.robot, self.walls):
            self.hand_vase += 1
        if ctx.phase == "rest" and ctx.step_idx >= 8:
            self.last_support = {
                i for i, h in enumerate(self.heads) if touch(h, self.table)
            }
            self.support |= self.last_support
            self.rest_foliage_ticks += int(touch(self.foliage, self.table))
            self.rest_stem_ticks += int(touch(self.stem, self.table))
        if ctx.phase in ("close", "feed", "lift", "flip", "align", "insert"):
            self.leaf_ticks += int(touch(self.robot, self.leaves))
            self.twig_ticks += int(touch(self.robot, self.foliage-self.leaves-set.union(*self.heads)))
        if ctx.phase == "settle":
            self.settle_wall_ticks += int(touch(self.rose, self.walls))
        if ctx.phase in ("release", "retract", "settle"):
            self.open_leaf_ticks += int(touch(self.robot, self.leaves))
            if touch(self.robot,self.rose):
                self.robot_rose_last = ctx.step_idx
        self.grip_contact = all(touch(p, self.stem) for p in self.pads)
        if (
            ctx.phase in ("close", "lift", "flip", "align", "insert")
            and self.grip_contact
        ):
            self.pinch_ticks += 1


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


class Expert:
    def __init__(self, ctx):
        ctx.expert = self
        self.contacts = Contacts(ctx)
        ctx.on_contact_substep = self.contacts.read
        ctx.on_post_physics = self.observe
        self.center = obj_pos(ctx, "vase")
        self.frames = {}
        self.held_pinch = False
        self.release_tilt = 180.0
        self.rest = []
        self.stable = 0
        self.final_samples = []
        self.max_tip = -1
        self.upright_clearance = 0.0
        self.entry_error = []
        self.width = 0.023
        self.clear_pose = None
        self.rot0 = None
        self.start_tcp = ctx.servo.tool_pos()[0].cpu().numpy().copy()

    def state(self, c):
        p = obj_pos(c, "rose")
        R = Rotation.from_quat(obj_quat_xyzw(c, "rose")).as_matrix()
        return p, R[:, 2]

    def observe(self, c):
        p, d = self.state(c)
        if c.phase == "rest" and c.step_idx >= 8:
            self.rest.append(np.r_[p, d, p + Rotation.from_quat(obj_quat_xyzw(c, "rose")).apply(GRASP_LOCAL)])
        if c.phase in ("flip", "align"):
            self.max_tip = max(self.max_tip, float(p[2]))
            if d[2] > math.cos(math.radians(3)):
                self.upright_clearance = max(self.upright_clearance, float(p[2]))
        if c.phase == "insert" and p[2] < MOUTH_Z:
            self.entry_error.append(
                float(
                    np.linalg.norm(
                        (p + d * (MOUTH_Z - p[2]) / max(0.001, d[2]))[:2]
                        - self.center[:2]
                    )
                )
            )
        if c.phase == "settle":
            self.final_samples.append(np.r_[p, d])
            inside = (
                np.linalg.norm(
                    (p + d * (MOUTH_Z - p[2]) / max(0.001, d[2]))[:2] - self.center[:2]
                )
                < 0.0198
            )
            good = inside and 0.005 < p[2] <= MOUTH_Z - 0.105 and d[2] > math.cos(math.radians(15))
            self.stable = (self.stable + 1) if good else 0

    def step(self, c):
        frame = c.step_idx
        # The crown stays on the felt while the pads feed up the bare shaft.
        # This gives the finger housings room above the lip at full insertion.
        k = frame if frame < 147 else (146 if frame < 207 else frame - 60)
        p, d = self.state(c)
        tool = c.servo.tool_pos()[0].cpu().numpy()
        hand = c.servo.hand_rot()[0].cpu().numpy()
        if k <= 22:
            self.pick = p + Rotation.from_quat(obj_quat_xyzw(c, "rose")).apply(GRASP_LOCAL) + UP * 0.003
            if k == 22:
                r = Rotation.from_quat(obj_quat_xyzw(c, "rose"))
                self.surface_clearance = float(p[2] + r.apply(grasp_section())[:, 2].min())
            yaw = math.atan2(d[1], d[0])
            self.rot0 = Rotation.from_euler("z", yaw) * Rotation.from_euler("x", np.pi)
        rot = self.rot0
        above = self.pick + UP * 0.095
        if k < 22:
            phase = "rest"
            goal = self.start_tcp
        elif k < 69:
            phase = "approach"
            goal = self.start_tcp + (above - self.start_tcp) * smooth((k - 22) / 36)
        elif k < 110:
            phase = "descend"
            goal = above + (self.pick - above) * smooth((k - 69) / 31)
        elif 147 <= frame < 207:
            phase = "feed"
            if frame == 147:
                self.pick_pinch = self.contacts.grip_contact
            rose_rot = Rotation.from_quat(obj_quat_xyzw(c, "rose"))
            # Clear the tips during the feed. Approach the scan from its flat
            # back so the pads can later escape away from the corollas.
            u = smooth((frame-155)/23)
            site = GRASP_LOCAL*(1-u) + CARRY_LOCAL*u
            goal = p + rose_rot.apply(site)
            goal += UP * (.001 + .021*smooth((frame-147)/9)*(1-smooth((frame-173)/13)))
            self.width = .027*smooth((frame-147)/8)*(1-smooth((frame-188)/12))
            if frame == 147:
                self.feed_entry_rot = self.rot0
            normal = np.array([.97,0.,-.243])
            normal /= np.linalg.norm(normal)
            closing = np.array([0.,-1.,0.])
            target_rot = rose_rot * Rotation.from_matrix(np.column_stack((
                np.cross(closing,normal),closing,normal)))
            if np.dot(self.feed_entry_rot.as_matrix()[:,1],target_rot.as_matrix()[:,1])<0:
                target_rot = target_rot * Rotation.from_euler("z",np.pi)
            turn = (target_rot * self.feed_entry_rot.inv()).as_rotvec()
            rot = Rotation.from_rotvec(turn*u) * self.feed_entry_rot
            if frame == 183:
                self.feed_goal = goal.copy()
                self.feed_rot = rot
            if frame >= 183:
                goal, rot = self.feed_goal, self.feed_rot
            self.rot0 = rot
            self.pick = goal.copy()
        elif k < 150:
            phase = "close"
            self.width = 0.023 + (0.0 - 0.023) * smooth((k - 110) / 29)
            goal = self.pick
        elif k < 234:
            phase = "lift"
            goal = self.pick + .316 * UP * smooth((k - 150) / 69)
        elif k < 318:
            phase = "flip"
            if k == 234:
                self.lift_hand = Rotation.from_matrix(hand)
                self.lift_tool = tool.copy()
                turn = np.cross(d, UP)
                self.turn = turn / max(np.linalg.norm(turn), 1e-8) * math.acos(np.clip(d[2], -1, 1))
            rot = Rotation.from_rotvec(self.turn * smooth((k - 234) / 68)) * self.lift_hand
            self.last_flip = rot
            goal = self.lift_tool
        elif k < 395:
            phase = "align"
            if self.clear_pose is None:
                self.clear_pose = p.copy()
            target = self.clear_pose + (self.center + UP * (MOUTH_Z + .040) - self.clear_pose) * smooth((k - 318) / 59)
            goal, rot = self.track_tip(p, d, tool, hand, target)
        elif k < 465:
            phase = "insert"
            target = self.center + UP * (MOUTH_Z + .040 - .148 * smooth((k - 395) / 59))
            goal, rot = self.track_tip(p, d, tool, hand, target)
        elif k < 493:
            phase = "release"
            if k == 465:
                self.release_tool = tool.copy()
                self.release_rot = Rotation.from_matrix(hand)
                self.release_depth = float(MOUTH_Z - p[2])
                self.held_pinch = self.contacts.grip_contact
                self.release_tilt = float(np.rad2deg(np.arccos(np.clip(d[2], -1, 1))))
                self.retreat = -hand[:,2] * .135
            self.width = .011 * smooth((k - 465) / 3) + .026 * smooth((k - 505) / 16)
            goal = self.release_tool + self.retreat * (smooth((k - 465) / 18) + .51 * smooth((k - 481) / 20)) + UP * .042 * smooth((k-505)/22)
            rot = self.release_rot
        else:
            phase = "retract" if k < 537 else "settle"
            self.width = .011 + .026 * smooth((k - 505) / 16)
            goal = self.release_tool + self.retreat * (smooth((k - 465) / 18) + .51 * smooth((k - 481) / 20)) + UP * .042 * smooth((k-505)/22)
            rot = self.release_rot
        c.phase = phase
        self.frames.setdefault(phase, frame)
        if os.getenv("D05_TRACE") and frame % 10 == 0:
            print(
                f"D05 {frame} {phase} tip={p.round(4)} stem={d.round(3)} tcp={tool.round(4)} target={goal.round(4)} width={self.width:.4f} bloom_support={self.contacts.support} pinch={self.contacts.grip_contact}",
                flush=True,
            )
        c.servo.command(
            torch.as_tensor(goal, dtype=torch.float32, device=c.device),
            torch.as_tensor(rot.as_matrix(), dtype=torch.float32, device=c.device),
            self.width,
            max_tool_step=0.013,
            orientation_weight=0.85,
            closing_weight=0.9,
        )

    def track_tip(self, p, d, tool, hand, target):
        # Use a slowly updated hand-to-tip transform. Direct per-frame pose
        # correction feeds finger compliance back into the next jaw movement.
        if not hasattr(self, "carry_rot"):
            self.carry_rot = self.last_flip
            self.carry_offset = tool - p
        cross = np.cross(d, UP)
        # Limit angular acceleration imparted to the 4 mm stem.
        trim = Rotation.from_rotvec(cross * min(.06, .0025 / max(1e-8, np.linalg.norm(cross))))
        self.carry_rot = trim * self.carry_rot
        desired_offset = tool - p
        self.carry_offset += np.clip(.07 * (desired_offset - self.carry_offset), -.0004, .0004)
        return target + self.carry_offset, self.carry_rot



def check(c):
    e = c.expert
    m = e.contacts
    rest = np.asarray(e.rest)
    mid = rest[:, 6:9]
    p, d = e.state(c)
    drift = np.linalg.norm(mid[-1, :2] - mid[0, :2]) * 1000
    final = np.asarray(e.final_samples)
    spread = (
        1000 * np.max(np.linalg.norm(final[-45:, :3] - final[-1, :3], axis=1))
        if len(final) >= 45
        else 1000.0
    )
    directions = final[-45:, 3:]
    swing = np.rad2deg(np.arccos(np.clip(directions @ directions[-1], -1.0, 1.0))).max()
    arm = c.scene["robot"].data
    offset = (arm.joint_pos.torch - arm.default_joint_pos.torch)[0, c.servo.arm_ids]
    metrics = {
        "ceramic_sliding_friction": CERAMIC_FRICTION,
        "final_arm_offset_rad": offset.detach().cpu().tolist(),
        "seed": c.ep_spec.seed,
        "spawn": c.ep_spec.to_meta_dict()["entity_poses"],
        "rest_foliage_contact_steps": m.rest_foliage_ticks,
        "rest_stem_table_steps": m.rest_stem_ticks,
        "rest_grasp_height_mm": float(mid[-1, 2] * 1000),
        "rest_grasp_surface_clearance_mm": e.surface_clearance * 1000,
        "initial_bare_stem_pinch": e.pick_pinch,
        "leaf_blade_gripper_contact_ticks": m.leaf_ticks,
        "twig_gripper_contact_ticks": m.twig_ticks,
        "leaf_contact_ticks_after_open_command": m.open_leaf_ticks,
        "last_robot_rose_contact_frame_after_open": m.robot_rose_last,
        "settle_vase_support_ticks": m.settle_wall_ticks,
        "bloom_support_ids": sorted(m.support),
        "bilateral_contact_before_open": e.held_pinch,
        "held_insertion_tilt_deg": e.release_tilt,
        "final_insertion_depth_mm": float((MOUTH_Z - p[2]) * 1000),
        "rest_drift_mm": float(drift),
        "bilateral_grasp_steps": m.pinch_ticks,
        "table_scrape_steps": m.scrapes,
        "entry_rim_contact_steps": m.strikes,
        "retract_rose_contact_steps": m.retract_contacts,
        "gripper_wall_contact_steps": m.hand_vase,
        "raised_tip_height_mm": e.max_tip * 1000,
        "upright_tip_height_mm": e.upright_clearance * 1000,
        "held_insertion_depth_mm": e.release_depth * 1000,
        "max_entry_axis_offset_mm": max(e.entry_error, default=1.0) * 1000,
        "final_pose_xyzw": [*p.tolist(), *obj_quat_xyzw(c, "rose").tolist()],
        "final_tip_z_mm": p[2] * 1000,
        "final_tilt_deg": np.rad2deg(np.arccos(np.clip(d[2], -1, 1))),
        "upright_settle_s": e.stable / 30,
        "final_axis_motion_deg": float(swing),
        "final_tip_motion_mm": float(spread),
        "phase_frames": e.frames,
    }
    good = (
        e.pick_pinch and 0.018 <= mid[-1,2] <= 0.026
        and m.rest_stem_ticks >= 30 and m.rest_foliage_ticks >= 30
        and m.settle_wall_ticks >= 45
        and e.surface_clearance >= 0.014
        and drift < 1.0
        and m.pinch_ticks >= 30
        and m.leaf_ticks == 0 and m.open_leaf_ticks == 0
        and m.scrapes == 0
        and m.strikes == 0
        and m.hand_vase == 0
        and e.upright_clearance > MOUTH_Z + .010
        and max(e.entry_error, default=1.0) < 0.004
        and e.held_pinch
        and e.release_tilt < 6.0
        and 0.105 <= e.release_depth <= 0.115
        and m.retract_contacts == 0
        and e.stable >= 45
        and spread < 2.0
        and swing < 2.0
    )
    return bool(good), metrics


def light_studio(stage):
    from pxr import Gf, UsdLux

    for name, scale in (("OverheadKey", 1.20), ("FrontFill", 1.44), ("RimSpec", 1.10)):
        light = UsdLux.RectLight.Get(stage, "/World/envs/env_0/LabStudio/Light_" + name)
        if light:
            intensity = light.GetIntensityAttr()
            intensity.Set(float(intensity.Get()) * scale)
    light = UsdLux.DomeLight.Get(stage, "/World/Light")
    light.GetIntensityAttr().Set(665.0)
    light.GetColorAttr().Set(Gf.Vec3f(1.0, 0.985, 0.969))


def flower_vase_task(closeup=False):
    return BenchTaskDef(
        task_id="3d_05_tulip_vase",
        modality="3d",
        robot_mode="franka_robotiq",
        title_en="Three-bloom Taman rose in a bisque ceramic vase",
        title_zh="法式烤边多头白玫瑰插入磨砂陶瓷花瓶",
        duration_s=22.0,
        build_entities=entities,
        sample_episode=sample,
        default_episode_seed=0,
        controller_factory=Expert,
        check_success=check,
        tactile_gripper=False,
        contact_pairs=[
            (
                side + "_stem",
                (f"/{side}_pad/{side}_pad1", f"/{side}_pad/{side}_pad2"),
                tuple("/TamanRose/Collision/" + name for name in (*FEATURES, *(f"StemExtension{i}" for i in range(3))) if name.startswith("Stem")),
            )
            for side in ("left", "right")
        ],
        post_scene_hook=light_studio,
        camera_eye=(0.775, 0.27, 0.675) if closeup else (1.12, 0.204, 0.622),
        camera_lookat=(0.465, 0.102, 0.197) if closeup else (0.465, -0.065, 0.267),
        camera_fov=24 if closeup else 48,
        video_width=640,
        video_height=640,
        audio_meta=TaskAudioMeta(
            mass_kg=0.014, prompt="A Taman rose settles inside a bisque vase."
        ),
    )


def probe_task(offset_mm):
    """Two positive/negative controls with the production assets and Newton/Warp contact buffer."""
    task = flower_vase_task()
    task.duration_s = 0.45
    task.sample_episode = None

    def probe_entities():
        items = entities()
        items["vase"].init_state.pos = (0.62, 0.44, 0.0)
        items["rose"].init_state.pos = (0.62 + offset_mm * 0.001, 0.44, MOUTH_Z + .065)
        items["rose"].init_state.rot = (0.0, 0.0, 0.0, 1.0)
        return items

    class Drop:
        def __init__(self, c):
            c.probe = self
            self.monitor = Contacts(c)
            self.first = None
            self.free_depth = 0.0
            self.done = False
            c.on_contact_substep = self.measure

        def step(self, c):
            c.phase = "gravity_drop"
            if os.getenv("D05_TRACE"):
                print(
                    "drop",
                    c.step_idx,
                    obj_pos(c, "rose"),
                    obj_pos(c, "vase"),
                    obj_quat_xyzw(c, "rose"),
                    flush=True,
                )

        def measure(self, c, t):
            if self.done:
                return
            m = self.monitor
            pairs = m.pairs()
            tip = obj_pos(c, "rose")
            if any(
                (a in m.stem and b in m.walls) or (b in m.stem and a in m.walls)
                for a, b in pairs
            ):
                self.first = float(tip[2])
                self.done = True
            else:
                self.free_depth = max(self.free_depth, float(MOUTH_Z - tip[2]))
                self.done = self.free_depth >= 0.08

    def result(c):
        p = c.probe
        ok = (
            (p.free_depth >= 0.075 and p.first is None)
            if offset_mm == 0
            else (p.first is not None and abs(p.first - MOUTH_Z) < 0.004)
        )
        return ok, {
            "offset_mm": offset_mm,
            "free_depth_mm": 1000 * p.free_depth,
            "first_stem_wall_contact_tip_z_m": p.first,
        }

    task.build_entities = probe_entities
    task.controller_factory = Drop
    task.check_success = result
    return task


def product_studio(stage):
    """Photograph the episode props on the same felt with the arm out of the shot."""
    from pxr import Gf, UsdGeom, UsdShade

    light_studio(stage)
    root = "/World/envs/env_0/"
    for name in ("Robot", "LabStudio/RobotPlate"):
        UsdGeom.Imageable(stage.GetPrimAtPath(root + name)).MakeInvisible()
    for panel in ("Back", "Left", "Right"):
        path = root + "LabStudio/MatCurtain" + panel + "/Surface"
        UsdShade.Shader.Get(stage, path).GetInput("diffuseColor").Set(
            Gf.Vec3f(.13, .122, .115))


def bouquet_start_task():
    """Photograph the settled start pose with both the cut tip and vase in frame."""
    task = flower_vase_task()
    task.post_scene_hook = product_studio
    task.duration_s = .70
    task.camera_eye = (.999, -.034, .249)
    task.camera_lookat = (.462, -.035, .071)
    task.camera_fov = 43.

    def check_rest(c):
        contacts = c.expert.contacts
        height = float(c.expert.rest[-1][-1] * 1000)
        return bool(18 <= height <= 26 and contacts.rest_stem_ticks and contacts.support), {
            "rest_grasp_height_mm": height, "bloom_support_ids": sorted(contacts.support)
        }

    task.check_success = check_rest
    return task


def bouquet_detail_task(report):
    """Rephotograph the hero episode's settled state, including its measured arm pose."""
    task = flower_vase_task(closeup=True)
    task.post_scene_hook = product_studio
    m = report["metrics"]
    if not report["success"]:
        raise ValueError("A settled, successful source episode is required")
    pose = np.array(m["final_pose_xyzw"])
    R = Rotation.from_quat(pose[3:])
    # The scan was captured from +local X. The open corollas face toward -Y.
    look = (pose[:3] + R.apply([.025,-.035,.250]) + VASE) * .5 - .012*UP
    eye = look + R.apply([.344,-.378,.263])
    task.camera_lookat = tuple(look)
    task.camera_eye = tuple(eye)
    task.camera_fov = 38.0
    task.duration_s = 0.60
    task.sample_episode = lambda rng, variant, seed: EpisodeSpec(
        seed,
        variant,
        entity_poses={"rose": tuple(pose)},
        robot_joint_noise={"robot": m["final_arm_offset_rad"]},
    )

    class Hold:
        def __init__(self, c):
            configure_jaws(c)
            self.q = c.scene["robot"].data.joint_pos.torch.clone()

        def step(self, c):
            c.phase = "settled_detail"
            c.scene["robot"].set_joint_position_target(self.q)

    task.controller_factory = Hold

    def check_detail(c):
        drift = float(np.linalg.norm(obj_pos(c, "rose") - pose[:3]))
        return drift < 0.002, {
            "source_seed": m["seed"],
            "rose_displacement_mm": drift * 1000,
        }

    task.check_success = check_detail
    return task
