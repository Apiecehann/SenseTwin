"""Use blade contact to control the scrape and track placement."""

from __future__ import annotations

import math

import numpy as np

from .aud04_assets import BLADE_TIP_X, BLADE_Z_OFFSET
from .tac_01_fragile_chip import PLATE_FLOOR_Z
from .task_kit import obj_pos, obj_quat_xyzw, quat_rotate_vec

TIP_STANDOFF = 0.029
DESCENT_STEP = 0.00082


def _tcp(ctx):
    return ctx.servo.tool_pos()[0].detach().cpu().numpy()


def _tip(ctx, x=BLADE_TIP_X):
    return obj_pos(ctx, "spatula") + quat_rotate_vec(
        obj_quat_xyzw(ctx, "spatula"),
        (x, 0.0, BLADE_Z_OFFSET),
    )


def _seated(ctx):
    inverse = obj_quat_xyzw(ctx, "spatula") * [-1.0, -1.0, -1.0, 1.0]
    relative = obj_pos(ctx, "patty") - obj_pos(ctx, "spatula")
    x, y, z = quat_rotate_vec(inverse, relative)
    # Keep the disc clear of the rear lip and the lower face over both
    # tines. These are plan-view bounds, independent of solver overlap.
    return all(
        (
            0.0995 + 0.022 < x < 0.132,
            abs(y) < 0.0185 - 0.016,
            BLADE_Z_OFFSET - 0.006 < z < BLADE_Z_OFFSET + 0.010,
        )
    )


def _force_trim(force):
    if force > 1.7:
        return min(0.00032, (force - 1.7) * 0.000085)
    if force < 0.40:
        return -0.000045
    return 0.0


class ScrapeMotion:
    def __init__(self, source, patty, grazing_rad, grasp_dz):
        self.source = source
        self.scrape_x = float(
            np.clip(patty[0], source[0] - 0.0025, source[0] + 0.0025)
        )
        tip_dy = 0.1360
        tip_dz = -BLADE_TIP_X * math.sin(
            grazing_rad
        ) + BLADE_Z_OFFSET * math.cos(grazing_rad)
        self.entry = np.array([self.scrape_x, source[1] - TIP_STANDOFF])
        self.y_entry_handle = self.entry[1] - tip_dy
        self.y_scoop_handle = source[1] + 0.0740 - tip_dy
        self.floor_handle_z = PLATE_FLOOR_Z - 0.015 - tip_dz + grasp_dz

    def reset(self, ctx):
        ctx.latched_handle_z = None
        ctx.latch_z0 = None
        ctx.glide_y = None
        ctx.scoop_tx = None
        ctx.scoop_ty = None
        ctx.scrape_contact_steps = 0
        ctx.peak_scrape_force_n = 0.0
        ctx.scrape_forces = []

    def on_post(self, ctx):
        if ctx.phase not in ("acoustic_touchdown", "scoop_slide_under"):
            return
        force = float(ctx.pair_forces.get("blade_plate", 0.0))
        tcp = _tcp(ctx)
        self._sample_contact(ctx, force, tcp)
        if ctx.phase == "scoop_slide_under":
            self._advance_glide(ctx, force, tcp)

    def _sample_contact(self, ctx, force, tcp):
        ctx.peak_scrape_force_n = max(ctx.peak_scrape_force_n, force)
        if force > 0.06:
            ctx.scrape_contact_steps += 1
            ctx.scrape_forces.append(force)
        if all((ctx.latched_handle_z is None, force >= 0.15, tcp[2] <= 0.105)):
            ctx.latch_z0 = float(tcp[2])
            ctx.glide_y = float(tcp[1])
            ctx.latched_handle_z = ctx.latch_z0

    def _advance_glide(self, ctx, force, tcp):
        if ctx.latched_handle_z is None:
            return
        # Integrate contact force to follow the plate floor during the glide.
        ctx.latched_handle_z = float(
            np.clip(
                ctx.latched_handle_z + _force_trim(force),
                ctx.latch_z0 - 0.006,
                ctx.latch_z0 + 0.004,
            )
        )
        advance = tcp[1] - self.y_entry_handle
        step_y = 0.00015 if advance < 0.010 else 0.00050
        ctx.glide_y = min(tcp[1] + 0.0025, ctx.glide_y + step_y)
        self._finish_scoop(ctx, tcp)

    def _finish_scoop(self, ctx, tcp):
        end_of_stroke = _tip(ctx)[1] >= self.source[1] + 0.083
        if ctx.scoop_ty is not None:
            return
        if end_of_stroke or _seated(ctx):
            ctx.scoop_tx = float(tcp[0])
            ctx.scoop_ty = float(tcp[1])

    def touchdown_pos(self, ctx):
        tcp = _tcp(ctx)
        if ctx.latched_handle_z is not None:
            return tcp
        xy = tcp[:2] + self.entry - _tip(ctx)[:2]
        height = max(self.floor_handle_z, tcp[2] - DESCENT_STEP)
        return np.array([*xy, height])

    def glide_pos(self, ctx):
        tcp = _tcp(ctx)
        if ctx.scoop_ty is not None:
            return tcp
        if ctx.latched_handle_z is None:
            height = max(self.floor_handle_z, tcp[2] - 0.00075)
            return np.array([self.scrape_x, self.y_entry_handle, height])
        x_err = np.clip(
            obj_pos(ctx, "patty")[0] - _tip(ctx, 0.132)[0], -0.009, 0.009
        )
        x = np.clip(
            tcp[0] + 0.45 * x_err, self.scrape_x - 0.018, self.scrape_x + 0.018
        )
        return np.array([x, ctx.glide_y, ctx.latched_handle_z])

    def _lift_xy(self, ctx):
        x = self.scrape_x if ctx.scoop_tx is None else ctx.scoop_tx
        y = self.y_scoop_handle if ctx.scoop_ty is None else ctx.scoop_ty
        return x, y

    def clear_rim_pos(self, ctx):
        x, y = self._lift_xy(ctx)
        base_z = 0.084 if ctx.latch_z0 is None else ctx.latch_z0
        return np.array([x, y, base_z + 0.055])

    def lift_pos(self, ctx):
        x, y = self._lift_xy(ctx)
        return np.array([x, y + 0.005, 0.165])


def _withdrawal(desired):
    start_step = None
    start_tip = None

    def waypoint(ctx, tip):
        nonlocal start_step, start_tip
        if start_step is None:
            start_step, start_tip = ctx.step_idx, tip.copy()
        # Blend off the placement pose continuously to avoid rocking the disc.
        fraction = min((ctx.step_idx - start_step) / 95.0, 1.0)
        blend = fraction**2 * (3.0 - 2.0 * fraction)
        return start_tip + blend * (desired - start_tip)

    return waypoint


def place_blade_tip(plate, y_offset, tip_height, x_offset=0.0, withdraw=False):
    desired = np.array([plate[0] + x_offset, plate[1] + y_offset, tip_height])
    trim = np.zeros(3)
    waypoint = (
        _withdrawal(desired) if withdraw else lambda _ctx, _tip: desired
    )

    def target(ctx):
        tip = _tip(ctx)
        error = waypoint(ctx, tip) - tip
        if abs(error[2]) < 0.012 and ctx.phase != "set_on_target":
            trim[2] = np.clip(trim[2] + 0.10 * error[2], -0.006, 0.006)
        return _tcp(ctx) + error + trim

    return target
