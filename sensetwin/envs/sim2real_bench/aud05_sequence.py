"""Construct the initial and corrective tuning strokes."""

import math

import numpy as np

from .aud05_instrument import HOLE_Y, PEG, STRING_X
from .aud05_sensing import ORIGIN
from .servos import rot_euler
from .task_kit import BimanualWaypoint, BimanualWaypointController


OPEN = 0.0078
GRIP = 0.0054
ROLL_STEP = 0.006
PEG_TARGET = ORIGIN + PEG - [0.005, 0, 0]
START = ORIGIN + [-STRING_X - 0.014, -HOLE_Y + 0.017, 0.081]
FINISH = START + [0.018, 0, 0]


def tuner_rot(c):
    delta = c.wrist_angle - c.command_angle
    c.command_angle += float(np.clip(delta, -ROLL_STEP, ROLL_STEP))
    return rot_euler(c.command_angle, device=c.device) @ rot_euler(
        0, 1.46, device=c.device
    )


def centered(c):
    arm = c.servo.right
    axis = arm.hand_rot()[0, :, 1].detach().cpu().numpy()
    tool = arm.tool_pos()[0].detach().cpu().numpy()
    error = (ORIGIN + PEG - tool) @ axis
    c.jaw_trim = np.clip(c.jaw_trim + 0.22 * error, -0.0006, 0.0006)
    delta = c.wrist_angle - c.command_angle
    lead = np.clip(delta, -ROLL_STEP, ROLL_STEP) * 0.03
    return PEG_TARGET + (c.jaw_trim - lead) * axis


def turn_gap(c):
    return GRIP if c.clutched else 0.0068


def offset(c):
    angle = c.command_angle
    return PEG_TARGET + c.clearance * np.array(
        [-0.002, -0.036 * math.sin(angle), 0.036 * math.cos(angle)]
    )


def advance(c):
    c.clearance = max(0, c.clearance - 1 / 45)
    return offset(c)


def withdraw(c):
    c.clearance = min(1, c.clearance + 1 / 45)
    return offset(c)


def sequence(ctx, pick_neutral, disengage, couple):
    ctx.clearance = 1.0
    ctx.jaw_trim = 0.0
    ctx.command_angle = ctx.wrist_angle

    def wp(name, tuner_pos, tuner_gap, pick_pos, **kw):
        return BimanualWaypoint(
            name,
            pick_pos,
            pick_neutral,
            0.0116,
            tuner_pos,
            tuner_rot,
            tuner_gap,
            symmetric_jaws=False,
            ori_weight=0.24,
            **kw,
        )

    w = approach(wp)
    for i, end in enumerate((FINISH, START, FINISH, START), 1):
        w.append(
            wp(
                f"pluck_{i}",
                centered,
                GRIP,
                end,
                tol=0.005,
                dwell=9,
                max_steps=37,
            )
        )
        if i < 4:
            w.append(
                wp(
                    f"turn_{i}",
                    centered,
                    turn_gap,
                    end,
                    on_enter=couple,
                    ori_tol=0.06,
                    dwell=110,
                    max_steps=118,
                    speed=0.009,
                )
            )

    w.append(
        wp(
            "release_peg",
            centered,
            OPEN,
            START + [0, 0, 0.055],
            on_enter=disengage,
            max_steps=45,
            dwell=6,
        )
    )
    w.append(
        wp(
            "retract",
            withdraw,
            OPEN,
            START + [0, 0, 0.075],
            max_steps=96,
            speed=0.006,
        )
    )
    return BimanualWaypointController(w)


def approach(wp):
    return [
        wp(
            "approach",
            offset,
            OPEN,
            START + [0, 0, 0.09],
            tol=0.001,
            dwell=8,
            max_steps=100,
        ),
        wp(
            "align_grips",
            advance,
            OPEN,
            START + [0, 0, 0.05],
            tol=0.004,
            dwell=50,
            max_steps=90,
            speed=0.006,
        ),
        wp(
            "grip_both",
            centered,
            GRIP,
            START + [0, 0, 0.03],
            tol=0.005,
            dwell=14,
            max_steps=26,
        ),
        wp(
            "ready_pluck",
            centered,
            GRIP,
            START,
            tol=0.005,
            dwell=5,
            max_steps=48,
        ),
    ]
