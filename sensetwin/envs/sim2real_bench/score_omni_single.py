"""Franka Omni mechanisms driven by measured poses and jaw positions."""

import math

import numpy as np

from .score_omni import aperture, local, near, place, tool
from .task_kit import obj_pos, obj_quat_xyzw, quat_rotate_vec


def drill(ctx, spec, bit_length):
    surface, axis, q, _, _, _, ctx.screw_s, washer = spec
    ctx.clutch_time_s = None
    ctx.unload_time_s = None
    ctx.engaged = False

    def drive(c):
        if not c.engaged:
            c.engaged = True
            c.emit(0.014, "ph2_bit_seated")
        c.screw_s = max(washer, c.screw_s - 0.0052 * c.dt)
        place(c, "screw", surface + c.screw_s * axis, q)
        c.custom_activity = 0.88
        c.custom_speed = 0.24
        if c.screw_s <= washer + 1e-5:
            c.clutch_time_s = c.time_s
            c.emit(0.040, "bosch_go_clutch_brake_click")

    def update(c):
        p = obj_pos(c, "drill")
        dq = obj_quat_xyzw(c, "drill")
        tip = p + quat_rotate_vec(dq, (0, 0, -bit_length))
        gap = np.linalg.norm(tip - (surface + c.screw_s * axis))
        if c.clutch_time_s is not None:
            _unload(c, gap)
            return
        held = near(p, tool(c, c.servo), 0.095)
        if all((held, aperture(c, c.servo) < 0.026, gap <= 0.018)):
            drive(c)

    return update


def _unload(c, gap):
    if gap > 0.018 and c.unload_time_s is None:
        c.unload_time_s = c.time_s


def _in_guides(c, rel, q):
    # The keyed blade must face the slot, allowing the scripted cocking.
    ram = obj_quat_xyzw(c, "ram")
    # Quaternion distance uses half the 6 degree orientation tolerance.
    if abs(np.dot(ram, q)) < math.cos(math.radians(3)):
        return False
    across = quat_rotate_vec(q, (1, 0, 0))
    along = quat_rotate_vec(q, (0, 1, 0))
    edge = rel + quat_rotate_vec(ram, (0, 0, -0.025))
    half = quat_rotate_vec(ram, (0, 0.061, 0))
    # Inner walls at 5.18 mm minus blade half-width of 1.3 mm.
    span = np.array([edge - half, edge + half])
    return all((
        max(abs(span @ across)) < 0.00388,
        max(abs(span @ along)) < 0.066,
    ))


def board(ctx, spec, poses, opened):
    deck, q, n = spec[:3]
    ctx.latch_open_rad = opened
    ctx.latch_clicked = False
    ctx.click_time_s = None
    ctx.release_time_s = None
    ctx.peak_insert_force_n = 0.0

    def close(c, h, rel):
        progress = np.clip((0.045 - h) / 0.011, 0, 1)
        angle = opened * (1 - progress)
        if angle >= c.latch_open_rad:
            return
        if _in_guides(c, rel, q):
            snap(c, progress, angle)

    def snap(c, progress, angle):
        _guide(c, opened)
        if progress >= 0.86:
            angle = 0.0
            c.latch_clicked = True
            c.click_time_s = c.time_s
            c.emit(0.038, "ddr4_dual_wing_latch_click")
        c.latch_open_rad = angle
        left, right = poses(deck, q, angle)
        place(c, "latch_l", *left)
        place(c, "latch_r", *right)

    def update(c):
        force = float(c.pair_forces.get("ram_slot", 0.0))
        c.peak_insert_force_n = max(c.peak_insert_force_n, force)
        width = aperture(c, c.servo)
        if c.latch_clicked:
            place(c, "ram", deck + 0.0318 * n, q)
            _release(c, width)
            return
        ram = obj_pos(c, "ram")
        rel = ram - deck
        h = float(rel @ n)
        held = near(tool(c, c.servo), ram, 0.075)
        if all((held, width < 0.022, 0.028 <= h < 0.045)):
            close(c, h, rel)

    return update


def _guide(c, opened):
    if c.latch_open_rad == opened:
        c.emit(0.010, "gold_fingers_enter_guides")


def _release(c, width):
    if width >= 0.022 and c.release_time_s is None:
        c.release_time_s = c.time_s


def lunchbox(ctx, spec, poses, height, perch, opened):
    deck, q = spec[:2]
    ctx.lid_dx, ctx.lid_dy = spec[-1]
    ctx.lid_dh = perch
    ctx.ang_front = ctx.ang_right = opened
    ctx.front_snapped = ctx.right_snapped = False
    ctx.seal_compressed = False
    ctx.peak_seal_force_n = 0.0

    def update(c):
        p = local(spec, tool(c, c.servo))
        p[2] -= height
        if c.seal_compressed:
            _wings(c, p, opened)
        else:
            _center(c, p)
        lid, front, right = poses(
            deck, q, c.lid_dx, c.lid_dy, c.lid_dh, c.ang_front, c.ang_right,
        )
        place(c, "box_lid", lid, q)
        place(c, "wing_front", *front)
        place(c, "wing_right", *right)

    return update


def _center(c, p):
    tab = (c.lid_dx, c.lid_dy, c.lid_dh + 0.028)
    if not near(p, tab, 0.019) or aperture(c, c.servo) >= 0.026:
        return
    if np.linalg.norm(p[:2]) < 0.007:
        c.lid_dx *= 0.82
        c.lid_dy *= 0.82
    _seal(c, p[2])


def _seal(c, z):
    if math.hypot(c.lid_dx, c.lid_dy) >= 0.002:
        return
    force = float(c.pair_forces.get("finger_lid", 0.0))
    c.peak_seal_force_n = max(c.peak_seal_force_n, force)
    c.lid_dh = min(c.lid_dh, max(0, z - 0.0255))
    if c.lid_dh <= 0.0008 or force >= 4.0:
        c.lid_dh = 0.0
        c.seal_compressed = True
        c.emit(0.010, "silicone_gasket_seated")


def _wings(c, p, opened):
    progress = np.clip((0.038 - p[2]) / 0.020, 0, 1)
    if near(p[:2], (-0.080, 0), 0.022):
        _snap(c, "front", opened, progress, 0.036)
    if near(p[:2], (0, -0.070), 0.022):
        _snap(c, "right", opened, progress, 0.038)


def _snap(c, side, opened, progress, energy):
    angle = "ang_" + side
    snapped = side + "_snapped"
    if getattr(c, snapped):
        return
    setattr(c, angle, min(getattr(c, angle), opened * (1 - progress)))
    if progress >= 0.65:
        setattr(c, angle, 0.0)
        setattr(c, snapped, True)
        c.emit(energy, f"locknlock_{side}_wing_snap")
