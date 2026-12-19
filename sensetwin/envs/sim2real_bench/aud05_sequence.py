"""Construct the initial and corrective tuning strokes."""

import math

from .aud05_instrument import (
    HOLE_Y,
    PEG,
    STRING_X,
)
from .aud05_sensing import (
    ORIGIN,
)
from .servos import aloha_top_down, rot_euler
from .task_kit import (
    BimanualWaypoint,
    BimanualWaypointController,
)


def sequence(
    ctx, pick_neutral, disengage, listen_and_turn, couple_and_turn
):
    def tuner_rot(c):
        return (
            rot_euler(c.wrist_angle, 0, 0, device=c.device) @ tuner_neutral
        )

    tuner_neutral = aloha_top_down(
        "right", yaw=-math.pi / 2, device=ctx.device
    )
    pick_rot = pick_neutral
    peg = ORIGIN + PEG
    rear = peg + [0.0, 0.014, 0.068]
    start = ORIGIN + [-STRING_X - 0.014, -HOLE_Y + 0.017, 0.081]
    finish = ORIGIN + [-STRING_X + 0.004, -HOLE_Y + 0.017, 0.081]

    def wp(name, tuner_pos, tuner_gap, pick_pos, pick_gap, **kw):
        return BimanualWaypoint(
            name,
            pick_pos,
            pick_rot,
            pick_gap,
            tuner_pos,
            tuner_rot,
            tuner_gap,
            symmetric_jaws=False,
            **kw,
        )

    w = approach(wp, rear, peg, start)

    def choose_strokes(c):
        if c.plucks and c.plucks[-1]["f0_hz"] < c.target_hz:
            w[5:-2] = tighten(wp, start, finish, peg, couple_and_turn)

    alternate(w, wp, start, finish, peg, choose_strokes, listen_and_turn)
    w.extend(
        [
            wp(
                "release_peg",
                peg,
                0.030,
                start + [0, 0, 0.055],
                0.009,
                on_enter=disengage,
                max_steps=45,
                dwell=6,
            ),
            wp(
                "retract",
                rear,
                0.030,
                start + [0, 0, 0.075],
                0.009,
                max_steps=35,
            ),
        ]
    )
    return BimanualWaypointController(w)


def tighten(wp, start, finish, peg, couple_and_turn):
    # Keep the loaded contact while taking up slack. Regulate the shaft
    # relative to the measured mounting angle on each subsequent pluck.
    seq = []
    for j in range(1, 4):
        end, across = (finish, start) if j % 2 else (start, finish)
        seq.extend(
            [
                wp(
                    f"turn_{j}",
                    peg,
                    0.0035,
                    end,
                    0.009,
                    on_enter=couple_and_turn,
                    ori_weight=0.72,
                    ori_tol=0.045,
                    dwell=10,
                    max_steps=60,
                ),
                wp(
                    f"pluck_{j + 1}",
                    peg,
                    0.0035,
                    across,
                    0.009,
                    tol=0.005,
                    dwell=9,
                    max_steps=37,
                    speed=0.008,
                ),
            ]
        )

    return seq


def alternate(w, wp, start, finish, peg, choose_strokes, listen_and_turn):
    callback = choose_strokes
    for i, end in enumerate((finish, start, finish, start)):
        w.append(
            wp(
                f"pluck_{i + 1}",
                peg,
                0.0042,
                end,
                0.009,
                tol=0.005,
                dwell=9,
                max_steps=37,
                speed=0.008,
                on_exit=callback,
            )
        )
        callback = None
        if i < 3:
            w.append(
                wp(
                    f"turn_{i + 1}",
                    peg,
                    0.0042,
                    end,
                    0.009,
                    on_enter=listen_and_turn,
                    ori_tol=0.06,
                    ori_weight=0.72,
                    dwell=12,
                    max_steps=60,
                    speed=0.009,
                )
            )


def approach(wp, rear, peg, start):
    return [
        wp(
            "approach",
            rear,
            0.030,
            start + [0, 0, 0.09],
            0.009,
            max_steps=58,
        ),
        wp(
            "align_grips",
            peg,
            0.023,
            start + [0, 0, 0.05],
            0.009,
            tol=0.005,
            dwell=4,
            max_steps=62,
        ),
        wp(
            "grip_both",
            peg,
            0.0042,
            start + [0, 0, 0.03],
            0.009,
            tol=0.005,
            dwell=14,
            max_steps=26,
        ),
        wp(
            "ready_pluck",
            peg,
            0.0042,
            start,
            0.009,
            tol=0.005,
            dwell=5,
            max_steps=48,
        ),
    ]
