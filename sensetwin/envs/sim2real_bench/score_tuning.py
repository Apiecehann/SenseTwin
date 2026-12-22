"""Measure swept pick crossings and framing in instrument coordinates."""

import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from sensetwin.sim.backends.newton_welds import relative_pose

from .aud01_props import visual_hulls
from .aud05_instrument import HOLE_Y, PEG, STRING_X, STRING_Z
from .aud05_tuning import LINE_DENSITY, ORIGIN, SCALE, TENSION_PER_RAD
from .benchmark_scoring import Tracker
from .score_pouring import place
from .servos import aloha_top_down
from .task_kit import obj_pos, obj_quat_xyzw, quat_rotate_vec


def mount(c):
    arm = c.servo.left
    index = c.env_id
    neutral = aloha_top_down("left", yaw=math.pi, device=c.device)
    rot = arm.hand_rot()[index].detach().cpu().numpy()
    rot = rot @ neutral.cpu().numpy().T @ np.diag([-1., -1., 1.])
    base = arm.tool_pos()[index] - c.scene.env_origins[index]
    base = base.cpu().numpy() - rot @ np.array([0, 0, .018])
    pick = place(c, "plectrum", [*base, *Rotation.from_matrix(rot).as_quat()])
    hand = arm.robot.data.body_link_pose_w.torch[[index], arm.hand_id]
    c.task.weld_bank.set_enabled(
        "pick_grasp", True, env_ids=[index],
        relative_poses=relative_pose(hand, pick),
    )


def _reset_shaft(c, uk):
    ids = torch.tensor([c.env_id], device=c.device)
    default = uk.data.default_joint_pos.torch[ids].clone()
    uk.write_joint_position_to_sim_index(position=default, env_ids=ids)
    uk.write_joint_velocity_to_sim_index(
        velocity=torch.zeros_like(default), env_ids=ids
    )
    target = uk.data.joint_pos_target.torch.clone()
    target[ids] = default
    uk.set_joint_position_target(target)


def _shells(entity, names, *, visible_only=False):
    hulls = visual_hulls(entity.cfg.spawn.usd_path, names)
    # ALOHA's gripper link carries no mesh. The base and fingers do.
    if visible_only and hulls:
        names = hulls.keys()
    return [(entity.body_names.index(n), hulls[n]) for n in names]


def _framed(c):
    for side in ("left", "right"):
        robot = getattr(c.servo, side).robot
        names = tuple(n for n in robot.body_names
                      if "gripper" in n or "finger" in n)
        shells = _shells(robot, names, visible_only=True)
        yield side + "_gripper", robot, shells
    uk = c.scene["ukulele"]
    yield "ukulele", uk, _shells(uk, ("Soundbox", "Button"))


class Framing:
    def __init__(self, c):
        self.eye = np.asarray(c.task.camera_eye)
        forward = np.asarray(c.task.camera_lookat) - self.eye
        forward /= np.linalg.norm(forward)
        horizontal = np.cross(forward, [0, 0, 1])
        horizontal /= np.linalg.norm(horizontal)
        vertical = np.cross(horizontal, forward)
        self.basis = np.stack((horizontal, vertical, forward))
        self.focal = 320 / math.tan(math.radians(c.task.camera_fov) / 2)
        self.entities = list(_framed(c))
        mic = c.scene["microphone"]
        points = visual_hulls(mic.cfg.spawn.usd_path, ("BOYA_BY_MM1",))
        c.frame_margin = {}
        pose = mic.data.root_link_pose_w.torch[c.env_id].cpu().numpy()
        self.measure(c, "BOYA", points["BOYA_BY_MM1"], pose)

    def measure(self, c, name, points, pose):
        origin = c.scene.env_origins[c.env_id].cpu().numpy()
        xyz = Rotation.from_quat(pose[3:]).apply(points) + pose[:3] - origin
        camera = (xyz - self.eye) @ self.basis.T
        pixels = self.focal * camera[:, :2] / camera[:, 2:]
        margin = 320 - np.max(np.abs(pixels))
        old = c.frame_margin.get(name, 320.)
        c.frame_margin[name] = min(old, float(margin))

    def update(self, c):
        for name, entity, shells in self.entities:
            links = entity.data.body_link_pose_w.torch
            poses = links[c.env_id, [i for i, _ in shells]].cpu().numpy()
            for (_, points), pose in zip(shells, poses):
                self.measure(c, name, points, pose)


def _crosses(prev, tip):
    dx = tip[0] - prev[0]
    if abs(dx) < .00005:
        return False
    t = (STRING_X - prev[0]) / dx
    cross = prev + (tip - prev) * t
    return all((0 < t <= 1, abs(cross[1] - HOLE_Y) <= .026,
                abs(cross[2] - STRING_Z) <= .007))


def _tip(c):
    root = obj_pos(c, "plectrum")
    quat = obj_quat_xyzw(c, "plectrum")
    tip = root + quat_rotate_vec(quat, (0, .017, .003)) - ORIGIN
    tip[:2] *= -1
    return tip


def _retracted(c):
    peg = max(c.pair_forces.get("peg_" + s, 0.) for s in ("left", "right"))
    origin = c.scene.env_origins[c.env_id]
    left = c.servo.left.tool_pos()[c.env_id] - origin
    right = c.servo.right.tool_pos()[c.env_id] - origin
    return all((peg <= .01, left[2] > .11, right[2] > PEG[2] + .03))


class Tuning(Tracker):
    def __init__(self, c):
        if not c.scripted:
            mount(c)
            _reset_shaft(c, c.scene["ukulele"])
            c.clutch_strokes = 0
        c.target_hz = c.ep_spec.params.get("target_hz", 440.)
        c.initial_cents = c.ep_spec.params.get("initial_cents", -20.)
        hz = c.target_hz * 2 ** (c.initial_cents / 1200)
        self.tension = (2 * SCALE * hz)**2 * LINE_DENSITY
        self.framing = Framing(c)
        self.previous = None
        c.plucks = []

    def after(self, c):
        uk = c.scene["ukulele"]
        self.framing.update(c)
        q = float(uk.data.joint_pos.torch[c.env_id, 0])
        tension = max(0., self.tension + q * TENSION_PER_RAD)
        hz = math.sqrt(tension / LINE_DENSITY) / (2 * SCALE)
        c.bearing_hz = hz
        c.retracted = _retracted(c)
        if not c.scripted:
            target = uk.data.joint_pos_target.torch.clone()
            target[c.env_id, 0] = q
            uk.set_joint_position_target(target)
        prev, self.previous = self.previous, _tip(c)
        if prev is None or not _crosses(prev, self.previous):
            return
        c.plucks.append(dict(time_s=round(c.time_s, 4), f0_hz=round(hz, 4),
                             shaft_rad=round(q, 6)))
        c.fill_fraction = float(np.clip((hz - 340) / 180, 0, 1))
        c.emit(.006, "pluck_%.3fHz" % hz)

    def result(self, c):
        if c.bearing_hz <= 0:
            return False, {"plucks": c.plucks, "released_pitch_hz": 0.}
        return super().result(c)
