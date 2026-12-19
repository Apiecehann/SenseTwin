"""Build the A04 robot waypoint sequence."""

from __future__ import annotations

import math

from .aud04_assets import HANDLE_REST_Z
from .aud04_scene import _spec
from .aud04_motion import (
    DESCENT_STEP, TIP_STANDOFF, ScrapeMotion, place_blade_tip,
)
from .servos import top_down_franka
from .tac_01_fragile_chip import PLATE_FLOOR_Z
from .task_kit import FrankaWaypoint, FrankaWaypointController, poise_ready

GRASP_DZ = -0.004


def _waypoint(*args, **kwargs):
    return FrankaWaypoint(*args, symmetric_jaws=False, **kwargs)


def factory(ctx):
    s_xy, t_xy, p_xy, r_xy, _ = _spec(ctx)

    r_pick = top_down_franka(yaw=0.0, device=ctx.device)
    grazing_deg = 2.0
    grazing_rad = math.radians(grazing_deg)
    r_graze_y = top_down_franka(
        yaw=0.5 * math.pi, roll=-grazing_rad, device=ctx.device
    )
    r_clear_y = top_down_franka(
        yaw=0.5 * math.pi, roll=math.radians(+7.5), device=ctx.device
    )
    r_place = top_down_franka(
        yaw=0.0, pitch=math.radians(5.0), device=ctx.device
    )
    r_carry_y = top_down_franka(
        yaw=0.5 * math.pi, roll=math.radians(+16.0), device=ctx.device
    )
    poise_ready(
        ctx,
        [
            (
                ctx.servo,
                (0.44, -0.10, 0.245),
                top_down_franka(yaw=0.20 * math.pi, device=ctx.device),
                0.038,
            )
        ],
        franka_joint_noise=True,
    )
    motion = ScrapeMotion(s_xy, p_xy, grazing_rad, GRASP_DZ)
    motion.reset(ctx)
    ctx.on_post_physics = motion.on_post
    wps = _pick_and_scrape(r_xy, r_pick, r_graze_y, motion)
    wps.extend(_carry(t_xy, r_clear_y, r_carry_y, motion))
    wps.extend(_place(t_xy, r_place))
    return FrankaWaypointController(wps)


def _pick_and_scrape(r_xy, r_pick, r_graze_y, motion):
    return [
        _waypoint(
            "hover_rack",
            (r_xy[0], r_xy[1], 0.160),
            r_pick,
            0.038,
            tol=0.006,
            max_steps=56,
            speed=0.016,
        ),
        _waypoint(
            "descend_rack",
            (r_xy[0], r_xy[1], HANDLE_REST_Z + GRASP_DZ),
            r_pick,
            0.038,
            tol=0.0025,
            dwell=5,
            max_steps=52,
            speed=0.0085,
        ),
        _waypoint(
            "grasp_handle",
            (r_xy[0], r_xy[1], HANDLE_REST_Z + GRASP_DZ),
            r_pick,
            0.0022,
            dwell=18,
            max_steps=24,
            speed=0.005,
        ),
        _waypoint(
            "lift_spatula",
            (r_xy[0], r_xy[1], 0.175),
            r_pick,
            0.0022,
            tol=0.010,
            max_steps=38,
            speed=0.011,
        ),
        _waypoint(
            "align_plate_entry",
            (motion.scrape_x, motion.y_entry_handle, 0.128),
            r_graze_y,
            0.0022,
            tol=0.005,
            ori_tol=0.06,
            dwell=5,
            max_steps=64,
            speed=0.011,
        ),
        _waypoint(
            "acoustic_touchdown",
            motion.touchdown_pos,
            r_graze_y,
            0.0022,
            tol=1e-5,
            dwell=1,
            max_steps=280,
            speed=DESCENT_STEP,
        ),
        _waypoint(
            "scoop_slide_under",
            motion.glide_pos,
            r_graze_y,
            0.0022,
            tol=1e-5,
            dwell=1,
            max_steps=410,
            speed=0.009,
        ),
    ]


def _carry(t_xy, r_clear_y, r_carry_y, motion):
    return [
        _waypoint(
            "scoop_clear_rim",
            motion.clear_rim_pos,
            r_clear_y,
            0.0022,
            tol=0.006,
            ori_tol=0.06,
            max_steps=36,
            speed=0.0044,
        ),
        _waypoint(
            "cradle_and_lift",
            motion.lift_pos,
            r_carry_y,
            0.0022,
            tol=0.008,
            ori_tol=0.06,
            max_steps=42,
            speed=0.0050,
        ),
        _waypoint(
            "transfer_over_target",
            place_blade_tip(t_xy, -0.018, 0.140),
            r_carry_y,
            0.0022,
            tol=0.007,
            max_steps=85,
            speed=0.0052,
        ),
    ]


def _place(t_xy, r_place):
    return [
        # Rotate at carry height so the handle can withdraw over bare
        # table beside the target, clear of the raised source plate.
        _waypoint(
            "turn_over_target",
            place_blade_tip(t_xy, 0.0, 0.120, 0.040),
            r_place,
            0.0022,
            tol=0.007,
            ori_tol=0.05,
            dwell=5,
            max_steps=120,
            speed=0.005,
            ori_weight=0.32,
        ),
        _waypoint(
            "lower_over_target",
            place_blade_tip(t_xy, 0.0, 0.045, 0.040),
            r_place,
            0.0022,
            tol=0.004,
            ori_tol=0.055,
            max_steps=65,
            speed=0.0038,
        ),
        _waypoint(
            "set_on_target",
            place_blade_tip(t_xy, 0.0, PLATE_FLOOR_Z + 0.001, 0.040),
            r_place,
            0.0022,
            tol=0.001,
            dwell=18,
            max_steps=280,
            speed=DESCENT_STEP,
        ),
        _waypoint(
            "withdraw_blade",
            place_blade_tip(
                t_xy, 0.0, PLATE_FLOOR_Z + 0.0010, -TIP_STANDOFF,
                withdraw=True,
            ),
            r_place,
            0.0022,
            tol=0.0003,
            dwell=24,
            max_steps=145,
            speed=0.0040,
        ),
        _waypoint(
            "retract_safe",
            place_blade_tip(t_xy, 0.0, 0.100, -0.052),
            r_place,
            0.0022,
            tol=0.008,
            dwell=10,
            max_steps=65,
            speed=0.005,
        ),
    ]
