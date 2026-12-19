"""A03 expert shake and placement motion."""

import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .aud03_fill import DEFAULT
from .servos import top_down_franka
from .task_kit import (
    FrankaWaypoint, FrankaWaypointController, obj_pos, obj_quat_xyzw,
    poise_ready,
)

Y = (-0.115, 0.045, 0.205)
PICK_X = 0.525
ZONE_X = 0.402


def _finish(ctx):
    ctx.episode_end_step = ctx.step_idx + round(2.5 / ctx.dt)


def _capture(ctx, name):
    hand = ctx.servo.hand_rot()[0].cpu().numpy()
    tin = Rotation.from_quat(obj_quat_xyzw(ctx, name))
    up = tin.apply([0, 0, 1])
    axis = np.cross(up, [0, 0, 1])
    norm = np.linalg.norm(axis)
    correction = Rotation.from_rotvec(
        axis * math.atan2(norm, up[2]) / max(norm, 1e-12)
    )
    ctx.place_rot = torch.as_tensor(
        correction.as_matrix() @ hand, device=ctx.device, dtype=torch.float32
    )
    delta = ctx.servo.tool_pos()[0].cpu().numpy() - obj_pos(ctx, name)
    ctx.place_offset = correction.apply(delta)


def _strokes(ctx, i, x, y, wp):
    name = f"tin_{i}"

    def begin(c):
        c.shake_origin = obj_pos(c, name)

    def track(c, k):
        c.shake_positions[i].append(obj_pos(c, name))

    def end(c):
        delta = obj_pos(c, name) - c.shake_origin
        c.stroke_spans[i].append(float(np.linalg.norm(delta[:2])))

    for k, dy in enumerate((0.026, -0.026, 0.026, -0.026)):
        rotation = top_down_franka(
            roll=math.copysign(0.12, dy), device=ctx.device
        )
        yield wp(
            f"shake_{k}", (x, y + dy, 0.155), 0.022, tol=0.006,
            speed=0.011, dwell=3, max_steps=26, orientation=rotation,
            on_enter=begin, on_step=track, on_exit=end,
        )


def _cycle(ctx, i, xy, flat):
    x, y = xy
    name = f"tin_{i}"

    def classify(c):
        c.guesses[i] = c.ep_spec.params.get("contents", DEFAULT)[i]

    def wp(label, pos, width, orientation=flat, **kw):
        return FrankaWaypoint(
            f"{name}_{label}", pos, orientation, width, **kw
        )

    def place(label, height, width, **kw):
        def dest(c):
            point = np.array([ZONE_X, Y[c.guesses[i]], height])
            return point + c.place_offset

        return wp(label, dest, width, lambda c: c.place_rot, **kw)

    yield wp("hover", (x, y, 0.142), 0.039, speed=0.008,
             tol=0.006, dwell=3, max_steps=105)
    yield wp("descend", (x, y, 0.046), 0.039, speed=0.006,
             tol=0.004, dwell=4, max_steps=55)
    yield wp("grasp", (x, y, 0.046), 0.022, dwell=18, max_steps=30)
    yield wp("lift", (x, y, 0.140), 0.022, speed=0.007, dwell=5, max_steps=30)
    yield from _strokes(ctx, i, x, y, wp)
    yield wp("classify", (x, y, 0.140), 0.022, on_enter=classify,
             dwell=8, max_steps=34, ori_tol=0.075,
             on_exit=lambda c: _capture(c, name))
    yield place("align", .122, .022, speed=.008, tol=.006,
                dwell=6, max_steps=95)
    yield place("place", .001, .022, tol=.003, speed=.005,
                dwell=12, max_steps=80)
    yield place("release", .002, .039, dwell=12, max_steps=18)
    yield wp("retract", lambda c: (
        np.array([ZONE_X, Y[c.guesses[i]], .125]) + c.place_offset
    ), .039, speed=.007, dwell=6, max_steps=38,
        on_enter=_finish if i == len(Y) - 1 else None)


def factory(ctx):
    starts = ctx.ep_spec.params.get("source_xy", [(PICK_X, y) for y in Y])
    ctx.guesses = [None] * len(Y)
    ctx.stroke_spans = [[] for _ in Y]
    ctx.shake_positions = [[] for _ in Y]
    flat = top_down_franka(yaw=0.0, device=ctx.device)
    poise_ready(ctx, [(ctx.servo, (0.46, -0.09, 0.165), flat, 0.039)])
    steps = []
    for i, xy in enumerate(starts):
        steps.extend(_cycle(ctx, i, xy, flat))
    return FrankaWaypointController(steps)
