"""Open a sealed telescoping paperboard box with two independent GelSight grippers."""
from __future__ import annotations

import math
import os

import numpy as np

from .harness import BenchTaskDef, TaskAudioMeta
from .mesh_kit import MeshAsset
from .randomization import EpisodeSpec, pose7_from_pos_quat, sample_arm_joint_noise
from .servos import aloha_top_down, rot_euler
from .tac06_camera import square_camera
from .tac07_paper import wrapped_paper, jewelry_insert
from .tac08_seal import set_seal_compliance
from .task_kit import (BimanualWaypoint, BimanualWaypointController, poise_ready_joints, obj_pos, obj_quat_xyzw,
                       quat_rotate_vec, quat_up_z, rigid_cfg)
from sensetwin.sim.backends.newton_materials import bind_materials
from .tac06_contacts import (normals as _normals, tool as _tool)
from sensetwin.sim.backends.newton_welds import Weld, WeldBank

ORIGIN = np.array([0.43, 0., 0.0003])
REVEAL = 0.018
BASE_MASS, LID_MASS = 0.026, 0.014
PARK = np.array([0.084, -0.025, 0.])


def _panel(asset, name, center, size, mat, bevel=0.0005):
    asset.add_beveled_box(name, center, size, mat, bevel=bevel)
    asset.add_col_box(name, center, size)


def _assets():
    tray = MeshAsset("GiftBoxTray", mass_kg=BASE_MASS)
    lid = MeshAsset("GiftBoxLid", mass_kg=LID_MASS)
    blush = wrapped_paper(tray, "DustyBlush", (0.74, 0.43, 0.42))
    cream = wrapped_paper(lid, "Ivory", (0.90, 0.85, 0.74))
    # The inner tray is 0.35 mm clear of each skirt wall. Two five-panel
    # shells permit an aligned lift and opposing rim contacts under tilt.
    for asset, x, y, wall, z0, z1, material, label in (
        (tray, 0.0419, 0.2069, 0.0013, 0.0028, 0.0304, blush, "Tray"),
        (lid, 0.045, 0.210, 0.0012, 0., 0.0128, cream, "Lid"),
    ):
        height = z1-z0
        for i, sign in enumerate((-1, 1)):
            _panel(asset, f"{label}Side{i}", (sign*(x-wall)/2, 0, (z0+z1)/2),
                   (wall, y, height), material, 0.00018)
            _panel(asset, f"{label}End{i}", (0, sign*(y-wall)/2, (z0+z1)/2),
                   (x-2*wall, wall, height), material, 0.00018)
    _panel(tray, "Floor", (0, 0, 0.0014), (0.0419, 0.2069, 0.0028), blush)
    jewelry_insert(tray)
    _panel(lid, "Top", (0, 0, 0.0134), (0.045, 0.210, 0.0012), cream)
    return tray, lid

def _sample(rng, variant_id, seed):
    origin = ORIGIN + (*rng.uniform(-0.002, 0.002, 2), 0.)
    return EpisodeSpec(seed=seed, variant_id=variant_id,
                       **square_camera((.775, -.091, .488), (.464, -.006, .044)),
                       robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", .012),
                       entity_poses={"base": pose7_from_pos_quat(origin),
                                     "lid": pose7_from_pos_quat(origin + (0, 0, REVEAL))})

def _waypoint(name, left, right, lg, rg, frames, rotations):
    return BimanualWaypoint(name, left, rotations[0], lg, right, rotations[1], rg,
                            dwell=frames, max_steps=frames, speed=0.008, ori_weight=0.55, symmetric_jaws=False)


def _controller(c):
    # Fixed tabletop IK solutions. Apply episode joint jitter before the first frame.
    poise_ready_joints(c, [
        ("robot_left", c.servo.left, (-0.53020, -0.05289, 0.46272, 0.0, 1.16097, -2.10099), 0.04),
        ("robot_right", c.servo.right, (0.58261, -0.02408, 0.41803, 0.0, 1.17684, 2.15341), 0.04),
    ])
    mode = os.environ.get("SENSETWIN_TAC_MODE", "tactile_closed_loop")
    if mode not in ("tactile_closed_loop", "blind_no_tactile"):
        raise ValueError(f"Unknown tactile mode {mode!r}")
    tactile = mode == "tactile_closed_loop"
    src = obj_pos(c, "base")
    l = src + (0, 0.082, 0.035)
    r = src + (0, -0.022, 0.014)
    raised = r + (0., 0., .039)
    park = r + PARK - (0, 0, REVEAL)
    left_grasp = aloha_top_down("left", yaw=math.pi, device=c.device)
    right_down = rot_euler(math.radians(15),0.,0.,device=c.device) @ aloha_top_down("right", yaw=math.pi, device=c.device)
    level_angle = 0.
    def right_grasp(ctx):
        nonlocal level_angle
        if ctx.drop_seen and ctx.phase in ("transfer","lower"):
            axis = quat_rotate_vec(obj_quat_xyzw(ctx,"lid"), (0.,1.,0.))
            level_angle = float(np.clip(level_angle-np.clip(.025*axis[2],-.001,.001),-.28,.28))
        return rot_euler(level_angle,0.,0.,device=ctx.device) @ right_down

    def seat_fraction(ctx):
        if ctx.phase == "seat_base":
            u = min(1., release_tick/82)
            return u*u*(3.-2.*u)
        return float(ctx.phase in ("retreat_tray","transfer","lower","open","withdraw"))
    def tray_rotation(ctx):
        return rot_euler(math.radians(7.5)*seat_fraction(ctx), 0., 0., device=ctx.device) @ left_grasp
    def counterstroke(ctx):
        u = min(1., max(0., (ctx.step_idx-pressure_start)/52.)) if pressure_start is not None else 0.
        return l - (0., 0., 0.004*u*u*(3.-2.*u))

    def tray_position(ctx):
        return l - (0., 0., (.006 + .009*seat_fraction(ctx)))


    rotations = [tray_rotation, right_grasp]
    # Start at the expected loaded half-aperture. Close slowly around that
    # feedforward value while averaging the individual contact impulses.
    nominal = {"left": .0184, "right": .0178}
    gaps = nominal.copy()
    filtered = {"left": 4., "right": 4.}
    def grip(side):
        def adjust(ctx):
            if not tactile:
                return nominal[side]
            filtered[side] += .18*(np.mean(_normals(ctx,side))-filtered[side])
            delta = np.clip((filtered[side]-4.)*.00008,-.00017,.00017)
            gaps[side] = float(np.clip(gaps[side]+delta,nominal[side]-.0025,nominal[side]+.0015))
            return gaps[side]
        return adjust

    gl_raw, gr_raw = grip("left"), grip("right")
    def ramp(feedback,side):
        ticks = 0
        def close(ctx):
            nonlocal ticks
            ticks += 1
            aperture = .038-ticks*.00044
            if aperture>nominal[side]:
                return aperture
            return feedback(ctx)
        return close
    gl, gr = ramp(gl_raw,"left"), ramp(gr_raw,"right")
    pressure_start = None
    probe = r.copy()
    def tension(ctx):
        nonlocal pressure_start
        if pressure_start is None:
            pressure_start = ctx.step_idx
        k = ctx.step_idx - pressure_start
        probe[:] = raised
        probe[2] += min(0.005, k*0.00008) if tactile else min(0.078, k*0.0035)
        if tactile:
            probe[0] += 0.00015*math.sin(k*0.16)
        return probe

    def register_drop(ctx):
        if not ctx.drop_seen:
            return
        ctx.on_post_physics = None
        lid = obj_pos(ctx, "lid")
        offset = _tool(ctx, "right") - lid
        park[:] = obj_pos(ctx, "base") + PARK + offset
        park[2] = max(.013, offset[2] + .0002)

    c.on_post_physics = register_drop
    def wp(name, lp, rp, lg, rg, frames):
        return _waypoint(name, lp, rp, lg, rg, frames, rotations)

    def move(name, end, frames):
        start = None
        tick = 0
        def position(ctx):
            nonlocal start, tick
            if start is None:
                start = _tool(ctx, "right")
            tick += 1
            u = min(1., tick/(frames-10))
            s = u**3*(10 + u*(-15+6*u))
            if tactile and not ctx.drop_seen:
                return probe
            goal = end() if callable(end) else end
            return start + s*(goal-start)
        cleared = name in ("transfer", "lower")
        return wp(name, (lambda ctx: l+(0,.045,.076)) if cleared else tray_position, position,
                  .034 if cleared else gl, gr, frames)

    place_start = None
    place_tick = 0
    def land(ctx):
        nonlocal place_start, place_tick
        if not ctx.drop_seen:
            return probe
        lid = obj_pos(ctx,"lid")
        tcp = _tool(ctx,"right")
        if place_start is None:
            place_start = lid[2]
        place_tick += 1
        u = min(1., place_tick/90)
        smooth = u**3*(10+u*(-15+6*u))
        wanted = place_start*(1.-smooth) + .0000*smooth
        park[2] = max(.0114,tcp[2]+np.clip(wanted-lid[2],-.0013,.0013))
        return park

    raise_tick = 0
    def expose(ctx):
        nonlocal raise_tick
        raise_tick += 1
        u = min(1., raise_tick/72)
        return r + (raised-r)*(u**3*(10+u*(-15+6*u)))

    def register_tray(ctx):
        l[:] = obj_pos(ctx,"base") + quat_rotate_vec(obj_quat_xyzw(ctx,"base"), (0., 0.082, -.0070))
        return l

    split_tick = 0
    def split(ctx):
        nonlocal split_tick
        split_tick += 1
        u = min(1., split_tick/85.)
        return r + (0., -0.06*u**3*(10+u*(-15+6*u)), .055)
    release_tick = 0
    def relax_base(ctx):
        nonlocal release_tick
        release_tick += 1
        return min(.034, gaps["left"] + 0.00016*release_tick)

    return BimanualWaypointController([
        wp("stage", l+(0,.015,.056), r+(0,0,.052), .040,.040,48),
        wp("approach", l+(0,0,.056), r+(0,0,.052), 0.043, 0.043, 55),
        wp("descend", l, r+(0,0,.035), 0.043, 0.043, 48),
        wp("align_lid", l, r, .038, .034, 36),
        wp("engage_lid", l, r, .038, gr, 80),
        # Lift the sealed box before pinching the exposed tray below the lid.
        wp("expose_base", l, expose, .038, gr, 86),
        wp("index_tray", register_tray, raised, .038, gr, 32),
        wp("pinch", l, raised, gl, gr, 85),
        wp("equalize", counterstroke, tension, gl, gr, 83),
        move("lift", r+(0,0,0.055), 92),
        wp("seat_base", tray_position, lambda ctx: split(ctx) if ctx.drop_seen else probe, relax_base, gr, 130),
        wp("retreat_tray", l+(0,.065,.003), lambda ctx: r+(0,-0.06,.055) if ctx.drop_seen else probe, .036, gr, 50),
        wp("clear_tray", l+(0,.065,.076), lambda ctx: r+(0,-0.06,.055) if ctx.drop_seen else probe, .036, gr, 32),
        move("transfer", lambda: park+(0,0,.046), 130),
        wp("lower", l+(0,.045,.076), land, .034, gr, 135),
        wp("open", l+(0,.045,.076), lambda ctx: park if ctx.drop_seen else probe, 0.033, .028, 24),
        wp("withdraw", lambda ctx: l+(0,.045,.035), lambda ctx: (park if ctx.drop_seen else probe)+(0,0,.052),
           0.033, 0.028, 40),
    ])


def _check(c):
    b, t = (obj_pos(c, key) for key in ("base", "lid"))
    bu, tu = (quat_up_z(obj_quat_xyzw(c, key)) for key in ("base", "lid"))
    xy = float(np.linalg.norm(b[:2]-t[:2]))
    park_error = float(np.linalg.norm(t[:2] - b[:2] - PARK[:2]))
    ok = (xy > 0.068 and park_error < 0.025 and b[2] < 0.025 and t[2] < 0.030 and min(bu,tu) > 0.90
          and c.rest_frames >= 8 and c.max_balanced>=10 and c.seal_open and c.drop_seen and c.max_gap > 0.034)
    return bool(ok), dict(base_z_m=b[2], lid_z_m=t[2], base_up_z=bu, lid_up_z=tu,
                          xy_dist_m=xy, park_error_m=park_error, max_base_lift_m=c.max_lift, max_gap_m=c.max_gap,
                          balanced_steps=c.max_balanced, seal_open=c.seal_open,
                          break_load_n=c.break_load, load_drop_seen=c.drop_seen,
                          after_drop_n=c.drop_load, peak_damping_n=c.peak_drag, rest_frames=c.rest_frames)


def task_tac_07_bimanual_damped_box() -> BenchTaskDef:
    def entities():
        bank = WeldBank([Weld("vacuum_seal", "GiftBoxTray", "GiftBoxLid", enabled=True)], 1).bind()
        task.weld_bank = bank
        set_seal_compliance(bank,["vacuum_seal"],("/GiftBox","_grip_pad_col"))
        bind_materials({"*/aloha_*_finger_grip_pad_col*": {"mu": 0.85, "condim": 4},
                        "*/GiftBox*/Collision/*": {"mu": 0.42}})
        base, lid = _assets()
        return {key: rigid_cfg(asset.root_name, asset.export("tac07_"+key), tuple(pos), kinematic=False)
                for key, asset, pos in (("base", base, ORIGIN), ("lid", lid, ORIGIN+(0,0,REVEAL)))}

    task = BenchTaskDef(
                        task_id="tac_07_bimanual_damped_box",
                        modality="tactile",
                        robot_mode="aloha_bimanual", title_en="Opening a slim half-height paperboard gift box",
                        title_zh="双臂触觉开盒", duration_s=40.6, video_width=640, video_height=640, default_episode_seed=0, build_entities=entities,
                        sample_episode=_sample, controller_factory=_controller,
                        check_success=_check, audio_meta=TaskAudioMeta(material="cardboard", mass_kg=LID_MASS),
                        contact_pairs=[("lid_support", ("GiftBoxLid",), ("/Table",)),
                                       ("base_support", ("GiftBoxTray",), ("/Table",))])
    return task
