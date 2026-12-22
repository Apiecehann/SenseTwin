"""Measure nominal pitch, blade crossings and camera margins."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .aud01_props import visual_hulls
from .aud05_instrument import (
    HOLE_Y,
    STRING_X,
    STRING_Z,
)
from .task_kit import (
    obj_pos,
    obj_quat_xyzw,
    quat_rotate_vec,
)

ORIGIN = np.array([0.435, 0.0, 0.0])
PICK_REST = (0.410, 0.275, 0.0)
SCALE = 0.337
LINE_DENSITY = 1780 * math.pi * 0.00043**2
TENSION_PER_RAD = 4.6e9 * math.pi * 0.00043**2 / 0.402 * 0.0036 / 14.0


BLADE = (0, 0.017, 0.003)


def blade(c):
    root = obj_pos(c, "plectrum")
    quat = obj_quat_xyzw(c, "plectrum")
    return blade_at(root, quat)


def blade_at(root, quat):
    tip = root + quat_rotate_vec(quat, BLADE) - ORIGIN
    tip[:2] *= -1  # instrument coordinates after the half-turn on the table

    return tip


def crosses(prev, tip):
    dx = tip[0] - prev[0]
    if abs(dx) < 0.00005 or (prev[0] - STRING_X) * (tip[0] - STRING_X) > 0:
        return False
    cross = prev + (tip - prev) * ((STRING_X - prev[0]) / dx)

    return all(
        (abs(cross[1] - HOLE_Y) <= 0.026, abs(cross[2] - STRING_Z) <= 0.007)
    )


def stroke(c):
    prev = c.previous_tip
    c.previous_tip = blade(c)
    eligible = all(
        (
            prev is not None,
            c.phase.startswith("pluck_"),
            c.phase not in c.pluck_phases,
        )
    )
    return eligible and crosses(prev, c.previous_tip)


def gripper(name):
    return "gripper" in name or "finger" in name


def framing(ctx, uk):
    eye = np.asarray(ctx.task.camera_eye)
    forward = np.asarray(ctx.task.camera_lookat) - eye
    forward /= np.linalg.norm(forward)
    horizontal = np.cross(forward, [0, 0, 1])
    horizontal /= np.linalg.norm(horizontal)
    basis = np.stack((horizontal, np.cross(horizontal, forward), forward))
    focal = 320 / math.tan(math.radians(ctx.task.camera_fov) / 2)
    framed = []
    for side, servo in [
        ("left", ctx.servo.left),
        ("right", ctx.servo.right),
    ]:
        names = tuple(n for n in servo.robot.body_names if gripper(n))
        hulls = visual_hulls(servo.robot.cfg.spawn.usd_path, names)
        framed.append(
            (
                side + "_gripper",
                servo.robot,
                [
                    (servo.robot.body_names.index(n), p)
                    for n, p in hulls.items()
                ],
            )
        )
    hulls = visual_hulls(uk.cfg.spawn.usd_path, ("Soundbox", "Button"))
    framed.append(
        (
            "ukulele",
            uk,
            [
                (uk.body_names.index(n), hulls[n])
                for n in ("Soundbox", "Button")
            ],
        )
    )
    mic = ctx.scene["microphone"]
    mic_points = visual_hulls(mic.cfg.spawn.usd_path, ("BOYA_BY_MM1",))[
        "BOYA_BY_MM1"
    ]
    ctx.frame_margin = {}

    def measure_margin(name, points):
        camera = (points - eye) @ basis.T
        margin = 320 - np.max(np.abs(focal * camera[:, :2] / camera[:, 2:]))
        ctx.frame_margin[name] = min(
            ctx.frame_margin.get(name, 320.0), float(margin)
        )

    mic_pose = mic.data.root_link_pose_w.torch[0].cpu().numpy()
    measure_margin(
        "BOYA",
        Rotation.from_quat(mic_pose[3:]).apply(mic_points) + mic_pose[:3],
    )

    def update():
        for name, entity, shells in framed:
            poses = (
                entity.data.body_link_pose_w.torch[0, [i for i, _ in shells]]
                .cpu()
                .numpy()
            )
            for (_, points), pose in zip(shells, poses):
                measure_margin(
                    name,
                    Rotation.from_quat(pose[3:]).apply(points) + pose[:3],
                )

    return update


def track(ctx, uk, initial_tension, disengage):
    update = framing(ctx, uk)

    def sense(c):
        update()
        measured = uk.data.joint_pos.torch
        travel = float(measured[0, 0]) - c.shaft_zero
        if c.phase.startswith(("grip", "ready", "pluck", "turn")):
            uk.set_joint_position_target(measured.clone())
        c.bearing_hz = math.sqrt(
            max(
                0.0,
                initial_tension + travel * TENSION_PER_RAD,
            )
            / LINE_DENSITY
        ) / (2 * SCALE)

        if stroke(c):
            record(c, float(measured[0, 0]), disengage)

    ctx.on_post_physics = sense


def record(c, q, disengage):
    hz = c.bearing_hz
    if c.phase == "pluck_4":
        # Park the measured shaft before either hand begins to unload.
        disengage(c)
        c.turn_stop = None
    c.pluck_phases.add(c.phase)
    c.plucks.append(
        {
            "time_s": round(c.time_s, 4),
            "f0_hz": round(hz, 4),
            "shaft_rad": round(q, 6),
        }
    )
    c.fill_fraction = float(np.clip((hz - 340) / 180, 0, 1))


def metrics(c):
    plucks = c.plucks
    cents = (
        abs(1200 * math.log2(plucks[-1]["f0_hz"] / c.target_hz))
        if plucks
        else None
    )
    moved = (
        abs(plucks[-1]["shaft_rad"] - plucks[0]["shaft_rad"])
        if len(plucks) > 1
        else 0.0
    )
    rest_error = abs(1200 * math.log2(c.bearing_hz / c.target_hz))

    return cents, moved, rest_error


def check(c):
    plucks = c.plucks
    cents, moved, rest_error = metrics(c)
    return all(
        (
            _retracted(c),
            len(plucks) >= 3,
            cents is not None and cents < 1,
            rest_error < 1,
            moved > 0.15,
            min(c.frame_margin.values()) >= 40,
        )
    ), {
        "minimum_image_margin_px": {
            k: round(v, 2) for k, v in c.frame_margin.items()
        },
        "released_pitch_hz": round(c.bearing_hz, 4),
        "tightening_regrasps": c.clutch_strokes,
        "released_error_cents": round(rest_error, 3),
        "target_hz": round(c.target_hz, 3),
        "initial_cents": round(c.initial_cents, 2),
        "plucks": plucks,
        "final_error_cents": None if cents is None else round(cents, 2),
        "measured_shaft_travel_deg": round(math.degrees(moved), 2),
    }


def _retracted(c):
    if getattr(c, "scripted", True):
        return c.phase == "retract"
    return c.retracted


def speaking_segment():
    nut = np.array([STRING_X, 0.161, STRING_Z])
    saddle = np.array([1.16 * STRING_X, -0.176, STRING_Z])
    return nut, saddle


def node_frame(fraction):
    """Locate the contact node on the asset's straight speaking segment."""
    nut, saddle = speaking_segment()
    direction = saddle - nut
    axis = direction / np.linalg.norm(direction)
    up = np.array([0.0, 0.0, 1.0])
    basis = np.stack((axis, np.cross(up, axis), up))
    return nut + fraction * direction, basis


def endpoint(ctx, frame):
    point, basis = frame
    angle = ctx.scene["ukulele"].data.joint_pos.torch[0, 0].item()
    return basis @ (blade(ctx) - point), float(angle)
