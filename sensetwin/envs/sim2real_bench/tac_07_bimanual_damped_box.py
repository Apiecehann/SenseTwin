"""Open a sealed telescoping paperboard box with two independent GelSight grippers."""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from .harness import BenchTaskDef, TaskAudioMeta
from .mesh_kit import MeshAsset
from .randomization import EpisodeSpec, pose7_from_pos_quat, sample_arm_joint_noise
from .servos import aloha_horizontal, aloha_top_down, rot_euler
from .tac06_camera import square_camera
from .tac07_paper import wrapped_paper, jewelry_insert
from .tac08_seal import set_seal_compliance
from .task_kit import (BimanualWaypoint, BimanualWaypointController, poise_ready_joints, obj_pos, obj_quat_xyzw,
                       quat_rotate_vec, quat_up_z, rigid_cfg)
from sensetwin.sim.backends.newton_materials import bind_materials
from sensetwin.sim.backends.newton_pair_force import PairNormalForce
from .tac06_contacts import (pad_monitors as _pad_monitors, pad_resultant as _pad_resultant,
                             normals as _normals, tool as _tool)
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


def _controller(c, seal):
    # Fixed tabletop IK solutions. Apply episode joint jitter before the first frame.
    poise_ready_joints(c, [
        ("robot_left", c.servo.left, (-0.53020, -0.05289, 0.46272, 0.0, 1.16097, -2.10099), 0.04),
        ("robot_right", c.servo.right, (0.58261, -0.02408, 0.41803, 0.0, 1.17684, 2.15341), 0.04),
    ])
    mode = os.environ.get("SENSETWIN_TAC_MODE", "tactile_closed_loop")
    if mode not in ("tactile_closed_loop", "blind_no_tactile"):
        raise ValueError(f"Unknown tactile mode {mode!r}")
    tactile = mode == "tactile_closed_loop"
    _pad_monitors(c, ("GiftBoxTray", "GiftBoxLid"))
    left_labels = tuple(label for label in c.sim.physics_manager.get_model().shape_label
                        if "/RobotLeft/" in label and "_finger_grip_pad_col" in label)
    lid_on_left = PairNormalForce(c.sim.physics_manager, left_labels, ("GiftBoxLid",), 1, c.device)
    floor_on_left = PairNormalForce(c.sim.physics_manager, left_labels, ("/Table",), 1, c.device)
    seal.reset([0])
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
    c.seal_open = False
    c.balanced = c.max_balanced = c.rest_frames = 0
    c.break_load = c.drop_load = None
    c.max_lift = c.max_gap = 0.
    c.load = c.left_load = 0.
    c.drop_seen = False
    c.trace = []
    load_ref = 0.
    pressure_start = None
    probe = r.copy()
    prev_offsets = None
    prev_gap = REVEAL
    damping_force = torch.zeros((1,1,3), dtype=torch.float32, device=c.device)
    c.peak_drag = 0.
    c.seal_load_time = 0.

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

    def post(ctx):
        nonlocal load_ref, prev_offsets, prev_gap
        base, lid = (obj_pos(ctx, key) for key in ("base", "lid"))
        left, right = _normals(ctx, "left"), _normals(ctx, "right")
        ctx.left_load, ctx.load = (_pad_resultant(ctx, s)[2].item() for s in ("left", "right"))
        offsets = np.stack((_tool(ctx, "left")-base, _tool(ctx, "right")-lid))
        slip = np.inf if prev_offsets is None else np.linalg.norm(offsets - prev_offsets, axis=1).max()
        prev_offsets = offsets
        up = min(quat_up_z(obj_quat_xyzw(ctx, s)) for s in ("base", "lid"))
        valid = (min(*left, *right) >= 1.8 and max(*left, *right) <= 7.5 and
                 up > math.cos(math.radians(3.5)) and slip < 0.00065)
        if not ctx.seal_open:
            ctx.balanced = ctx.balanced + 1 if valid else 0
            ctx.max_balanced = max(ctx.max_balanced, ctx.balanced)
            # Break a pressure seal under sustained opposing axial loads.
            # Each object's weight is included before comparing the two ends.
            separating = min(ctx.load-LID_MASS*9.81, -ctx.left_load+BASE_MASS*9.81)
            if separating >= 1.4:
                ctx.seal_load_time += ctx.dt
            else:
                ctx.seal_load_time = 0.
            if ctx.seal_load_time >= .18:
                seal.set_enabled("vacuum_seal", False, env_ids=[0])
                ctx.seal_open, ctx.break_load = True, ctx.load
        gap = lid[2]-base[2]
        # Air leaks past the four rims as overlap vanishes. The thin-wall
        # colliders carry oblique loads independently of this axial drag.
        overlap = float(np.clip((.0304-gap)/(.0304-REVEAL),0.,1.))
        velocity = (gap-prev_gap)/ctx.dt
        prev_gap = gap
        if ctx.seal_open:
            drag = float(np.clip(14.0*overlap*velocity,-.65,.65))
            ctx.peak_drag = max(ctx.peak_drag,abs(drag))
            damping_force[0,0,2] = drag
            ctx.scene["base"].permanent_wrench_composer.set_forces_and_torques_index(forces=damping_force,is_global=True)
            ctx.scene["lid"].permanent_wrench_composer.set_forces_and_torques_index(forces=-damping_force,is_global=True)
        is_scripted = bool(getattr(ctx, "scripted", True))
        if (ctx.phase in ("pinch","equalize","lift") or not is_scripted) and not ctx.drop_seen:
            load_ref = max(load_ref,ctx.break_load or 0.)
            if ctx.left_load < -0.25:
                load_ref = max(load_ref, ctx.load)
            if (ctx.seal_open and load_ref > 1.4 and ctx.load < 0.55*load_ref
                    and min(right) >= 1.8):
                ctx.drop_seen, ctx.drop_load = True, ctx.load
                park[:] = base + PARK + (_tool(ctx,"right")-lid)
                park[2] = max(.013, (_tool(ctx,"right")-lid)[2]+.0002)
        if os.getenv("SENSETWIN_TAC_DIAG") and ctx.step_idx % 12 == 0:
            print("left_tcp", np.round(1000*(_tool(ctx,"left")-base),1), "z_axis",ctx.servo.left.hand_rot()[0,2,:].detach().cpu().numpy().round(3), "width", gaps["left"],flush=True)
            if ctx.phase in ("pinch","equalize"):
                arm = ctx.servo.left
                actual = arm.robot.data.joint_pos.torch[0,arm.finger_ids].detach().cpu().numpy()
                print("left actual width, lid and table loads",actual.round(4),
                      round(lid_on_left.read()[0].item(),3),round(floor_on_left.read()[0].item(),3),flush=True)
            print("box",ctx.step_idx,ctx.phase,np.round([*left,*right,ctx.left_load,ctx.load,slip,up,base[2],lid[2]],4),flush=True)
        ctx.max_lift = max(ctx.max_lift, base[2]-src[2])
        ctx.max_gap = max(ctx.max_gap, lid[2]-base[2])
        at_rest = (ctx.pair_forces["lid_support"] > 0.55*LID_MASS*9.81 and ctx.pair_forces["base_support"] > 0.55*BASE_MASS*9.81
                   and max(*left, *right) < 0.1 and (ctx.phase == "withdraw" or not is_scripted))
        ctx.rest_frames = ctx.rest_frames+1 if at_rest else 0
        ctx.trace.append([ctx.time_s, *left, *right, ctx.left_load, ctx.load, base[2], lid[2],
                          np.linalg.norm(base[:2]-lid[:2])])

    c.on_post_physics = post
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
    bank = None
    def entities():
        nonlocal bank
        bank = WeldBank([Weld("vacuum_seal", "GiftBoxTray", "GiftBoxLid", enabled=True)], 1).bind()
        set_seal_compliance(bank,["vacuum_seal"],("/GiftBox","_grip_pad_col"))
        bind_materials({"*/aloha_*_finger_grip_pad_col*": {"mu": 0.85, "condim": 4},
                        "*/GiftBox*/Collision/*": {"mu": 0.42}})
        base, lid = _assets()
        return {key: rigid_cfg(asset.root_name, asset.export("tac07_"+key), tuple(pos), kinematic=False)
                for key, asset, pos in (("base", base, ORIGIN), ("lid", lid, ORIGIN+(0,0,REVEAL)))}

    return BenchTaskDef(task_id="tac_07_bimanual_damped_box", modality="tactile",
                        robot_mode="aloha_bimanual", title_en="Opening a slim half-height paperboard gift box",
                        title_zh="双臂触觉开盒", duration_s=40.6, video_width=640, video_height=640, default_episode_seed=0, build_entities=entities,
                        sample_episode=_sample, controller_factory=lambda c: _controller(c, bank),
                        check_success=_check, audio_meta=TaskAudioMeta(material="cardboard_2", mass_kg=LID_MASS),
                        contact_pairs=[("lid_support", ("GiftBoxLid",), ("/Table",)),
                                       ("base_support", ("GiftBoxTray",), ("/Table",))])
