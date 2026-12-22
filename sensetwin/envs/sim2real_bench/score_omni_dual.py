"""Kinematic ALOHA props respond to both measured grippers."""

import math

import numpy as np

from .score_omni import aperture, local, near, place, tool
from .sim26_common import quat_mul_xyzw
from .task_kit import euler_quat, obj_pos, obj_quat_xyzw, quat_rotate_vec

FLAT = (0, 0, 0, 1)
SPINE = (0, 0.035, 0.011)


def stapler(ctx, spec, head, opened, tray):
    deck, q = spec[:2]
    ctx.head_rad = opened
    ctx.card_carried = ctx.card_placed = False
    ctx.backstop_seated = ctx.staple_clinched = ctx.head_rebounded = False
    ctx.card_pose_p = obj_pos(ctx, "card")
    ctx.card_pose_q = obj_quat_xyzw(ctx, "card")

    def update(c):
        left = tool(c, c.servo.left)
        right = local(spec, tool(c, c.servo.right))
        _card(c, spec, left, tray)
        seated = _feed(c, local(spec, c.card_pose_p))
        _press(c, right, seated, opened)
        place(c, "card", c.card_pose_p, c.card_pose_q)
        place(c, "stapler_head", *head(deck, q, c.head_rad))
        if c.staple_clinched:
            offset = quat_rotate_vec(c.card_pose_q, (0, -0.037, 0.0018))
            place(c, "staple_pin", c.card_pose_p + offset, c.card_pose_q)

    return update


def _card(c, spec, left, tray):
    if c.card_placed:
        return
    if aperture(c, c.servo.left) >= 0.019:
        _release(c, tray)
        return
    _transport(c, spec, left)


def _transport(c, spec, left):
    grip = c.card_pose_p + quat_rotate_vec(c.card_pose_q, SPINE)
    c.card_carried |= bool(near(left, grip, 0.023))
    if c.card_carried:
        c.card_pose_q = spec[1] if near(left, spec[0], 0.20) else FLAT
        c.card_pose_p = left - quat_rotate_vec(c.card_pose_q, SPINE)


def _release(c, tray):
    if not c.card_carried:
        return
    c.card_carried = False
    offset = c.card_pose_p - tray
    if np.linalg.norm(offset[:2]) < 0.045 and abs(offset[2]) < 0.035:
        c.card_placed = True
        c.card_pose_p[2] = 0.0085
        c.card_pose_q = FLAT


def _feed(c, p):
    x, y, z = p
    seated = all((abs(x) < 0.022, 0.055 <= y <= 0.095, 0 < z < 0.045))
    seated = seated and c.card_carried
    if seated and not c.backstop_seated:
        c.backstop_seated = True
        c.emit(0.008, "card_seated_on_throat_backstop")
    return seated


def _press(c, right, seated, opened):
    if not near(right[:2], (0, 0.006), 0.027) or right[2] > 0.088:
        c.head_rad = min(opened, c.head_rad + 0.045)
        c.head_rebounded |= bool(
            c.staple_clinched and c.head_rad >= opened * 0.85
        )
        return
    progress = np.clip((0.088 - right[2]) / 0.022, 0, 1)
    c.head_rad = opened * (1 - progress)
    if all((progress >= 0.78, seated, not c.staple_clinched)):
        c.staple_clinched = True
        c.head_rad = math.radians(1.0)
        c.emit(0.042, "deli_stapler_metal_pierce_clinch")


def battery(ctx, spec, poses):
    deck, q, n = spec[:3]
    nose = quat_mul_xyzw(q, euler_quat(rx=math.radians(-12)))
    ctx.left_braced = ctx.spring_compressed = False
    ctx.cell_seated = ctx.buzzer_heard = ctx.carrying_cell = False
    ctx.spring_comp_m = ctx.btn_dep_m = 0.0
    ctx.cell_p = obj_pos(ctx, "battery")
    ctx.cell_q = obj_quat_xyzw(ctx, "battery")

    def update(c):
        left = local(spec, tool(c, c.servo.left))
        right = tool(c, c.servo.right)
        r = local(spec, right)
        braced = near(left, (0, 0.088, 0.030), 0.030)
        c.left_braced |= bool(braced)
        if not c.cell_seated:
            _carry(c, right, n)
            if c.carrying_cell and braced:
                _insert(c, r, spec, nose)
        else:
            _button(c, r)
        place(c, "battery", c.cell_p, c.cell_q)
        sp, btn = poses(deck, q, c.spring_comp_m, c.btn_dep_m)
        place(c, "neg_spring", sp, q)
        place(c, "test_btn", btn, q)

    return update


def _carry(c, right, n):
    if aperture(c, c.servo.right) >= 0.019:
        c.carrying_cell = False
        return
    c.carrying_cell |= bool(near(right, c.cell_p, 0.022))
    if c.carrying_cell:
        c.cell_p = right - 0.004 * n


def _insert(c, r, spec, nose):
    deck, q, n, _, y = spec[:5]
    in_bay = near(r[:2], (0, -0.0225), 0.016)
    if not in_bay or not 0.020 <= r[2] <= 0.060:
        return
    c.cell_q = _tilt(r[2], nose, q)
    if not c.spring_compressed:
        c.spring_comp_m = np.clip(r[1] + 0.024, 0, 0.0055)
        _spring(c)
        return
    _seat(c, r[2], deck - 0.0225 * y + 0.0268 * n)


def _tilt(z, nose, level):
    return nose if z > 0.048 else level


def _seat(c, z, center):
    if z <= 0.048:
        c.cell_seated = True
        c.carrying_cell = False
        c.spring_comp_m = 0.002
        c.cell_p = center
        c.emit(0.024, "battery_pos_clip_seated")


def _spring(c):
    if c.spring_comp_m >= 0.0025:
        c.spring_compressed = True
        c.emit(0.010, "helical_spring_compressed")


def _button(c, r):
    if not near(r, (0, -0.074, 0.040), 0.018):
        c.btn_dep_m = max(0, c.btn_dep_m - 0.0008)
        return
    c.btn_dep_m = np.clip(0.048 - r[2], 0, 0.0032)
    if c.btn_dep_m >= 0.0012:
        c.custom_activity = 0.90
        c.custom_speed = 0.22
        c.fill_fraction = 0.92
        _beep(c)


def _beep(c):
    if not c.buzzer_heard:
        c.buzzer_heard = True
        c.emit(0.034, "test_button_2p4khz_power_beep")
