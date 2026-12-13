"""Tactile insertion of the SSI-320 adapter in a GW-C105 IEC distribution strip."""
from __future__ import annotations

import math
import os

import numpy as np
from pxr import Sdf, UsdPhysics

from sensetwin.envs.sim2real_bench.harness import BenchTaskDef, TaskAudioMeta
from .tac02_iec_geometry import BODY, BLADE, PICK_XY, PINS, RIM, SKIRT, SLOT, STATION, build
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec, pose7_from_pos_quat, sample_arm_joint_noise
from sensetwin.envs.sim2real_bench.servos import top_down_franka
from sensetwin.sim.backends import RigidBodyMaterialBaseCfg
from sensetwin.envs.sim2real_bench.task_kit import (
    poise_ready, FrankaWaypoint, FrankaWaypointController, obj_pos, obj_quat_xyzw,
    quat_rotate_vec, quat_up_z, quat_yaw, rigid_cfg, yaw_quat,
)


DECK = RIM
STOP_DEPTH = SKIRT
PICK_HEIGHT = 0.049


def _axes(yaw):
    cs, sn = math.cos(yaw), math.sin(yaw)
    return np.array([[cs, -sn], [sn, cs]])


def _poses(xy, yaw, error):
    rot = _axes(yaw)
    q = yaw_quat(yaw)
    dst = xy + rot @ (0, STATION)
    src = xy + rot @ PICK_XY
    return {k: pose7_from_pos_quat((*p, z), q) for k, p, z in (
        ("base", xy, 0), ("guide", dst, 0), ("deck", dst + rot @ error, 0),
        ("plug", src, 0.00005))}



def _entities():
    poses = _poses(np.array([0.48, 0]), 0, (0.00015, 0.00032))
    entities = {}
    for k, a in build().items():
        for shape in a.stage.Traverse():
            if shape.HasAPI(UsdPhysics.CollisionAPI):
                shape.CreateAttribute("newton:contactGap", Sdf.ValueTypeNames.Float).Set(0.0003)
        cfg = rigid_cfg(a.root_name, a.export("tac02_" + k), tuple(poses[k][:3]),
                        rot=tuple(poses[k][3:]), kinematic=k != "plug")
        if k != "base":
            cfg.spawn.physics_material = RigidBodyMaterialBaseCfg(static_friction=0.32, dynamic_friction=0.26)
        entities[k] = cfg
    return entities


def _sample(rng, variant_id, seed):
    xy = np.array((0.48, 0)) + rng.uniform(-0.018, 0.018, 2)
    yaw = math.radians(rng.uniform(-14, 14))
    # The internal insulator can be slightly eccentric inside the fixed metal cutout.
    error = rng.uniform(-0.00035, 0.00035, 2)
    return EpisodeSpec(seed=seed, variant_id=variant_id, entity_poses=_poses(xy, yaw, error),
                       robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.008),
                       params={"insert_offset_mm": (1000 * error).tolist()})


def _tool(c):
    return c.servo.tool_pos()[0].detach().cpu().numpy().astype(float)


def _controller(c):
    # Short contact time constant for the rigid nylon terminal block and insert.
    # The default 20 ms solver compliance can absorb a sub-millimetre interference.
    import mujoco
    import warp as wp
    solver = c.sim.physics_manager._solver
    mj = solver.mj_model
    ref = wp.to_torch(solver.mjw_model.geom_solref)
    imp = wp.to_torch(solver.mjw_model.geom_solimp)
    for i in range(mj.ngeom):
        name = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if "/C13TargetInsert/" in name or "/SSI320/Collision/" in name:
            ref[..., i, 0] = 0.004
            imp[..., i, :2] = 0.99
    mode = os.environ.get("SENSETWIN_TAC_MODE", "tactile_closed_loop")
    if mode not in ("tactile_closed_loop", "blind_no_tactile"):
        raise ValueError(f"Unknown tactile mode {mode!r}")
    closed = mode == "tactile_closed_loop"
    poise_ready(c, [(c.servo, (0.45, -0.10, 0.145), top_down_franka(device=c.device), 0.036)],
                franka_joint_noise=True)
    src, dst = obj_pos(c, "plug"), obj_pos(c, "guide")
    yaw = quat_yaw(obj_quat_xyzw(c, "guide"))
    frame, rot = _axes(yaw), top_down_franka(yaw, device=c.device)
    pick = src + (0, 0, PICK_HEIGHT)
    above = np.array([*dst[:2], RIM + PICK_HEIGHT + 0.005])
    tilt = np.zeros(2)
    w_hold, w_open = 0.012, 0.036
    c.butt_force = c.peak_mate = 0.0
    c.source_table_load = 0.0
    c.release_frames = 0
    c.butt_seen = c.drop_seen = False
    c.min_rim_gap = math.inf
    c.search_loads = []
    c.peak_pad = 0.0
    offset = np.zeros(2)
    align_trim = np.zeros(2)
    z = above[2]
    grasp_standoff = PICK_HEIGHT
    contact_z = None
    search_ticks = 0
    filtered_force = 0.0
    released = False
    c.depth_before_release = 0.0

    def align(ctx):
        # The external shell is visible above the guide throughout this phase.
        p = obj_pos(ctx, "plug")
        align_trim[:] = np.clip(align_trim + 0.32 * (dst[:2] - p[:2]), -0.005, 0.005)
        return above + (*align_trim, 0)

    def start_insert(ctx):
        nonlocal z, grasp_standoff
        z = _tool(ctx)[2]
        grasp_standoff = z - obj_pos(ctx, "plug")[2]

    def insert(ctx):
        nonlocal z, search_ticks, contact_z, filtered_force
        # The visible rigid shell provides a pose estimate in both modes;
        # its CAD datum is at the tip. The internal insert pose is unobserved.
        tip = obj_pos(ctx, "plug")
        if closed:
            up = quat_rotate_vec(obj_quat_xyzw(ctx,"plug"),(0,0,1))
            tilt[:] = np.clip(tilt+np.clip(.040*np.array([up[1],-up[0]]),-.002,.002),-.16,.16)
        approach_step = 0.00013 if DECK - 0.001 < tip[2] < DECK + 0.003 else 0.00048
        if closed:
            force = ctx.pair_forces["plug_receptacle"]
            filtered_force += 0.30 * (force - filtered_force)
            if contact_z is None and force > 3.5 and tip[2] > DECK - STOP_DEPTH + 0.005:
                contact_z = tip[2]
                ctx.butt_seen = True
            if contact_z is not None and not ctx.drop_seen:
                # Cross in fixture axes. Integrate normal load independently of XY.
                if tip[2] < contact_z - 0.002:
                    ctx.drop_seen = True
                else:
                    # Dwell for the axial servo at each point of the cross.
                    stops = ((1, 0), (0, 1), (-1, 0), (0, -1))
                    station = (max(0, search_ticks - 25) // 49) % 4
                    goal = np.array(stops[station]) * 0.00113 if search_ticks >= 25 else np.zeros(2)
                    offset[:] += np.clip(goal - offset, -0.00011, 0.00011)
                    search_ticks += 1
            if contact_z is not None and not ctx.drop_seen:
                z += np.clip(0.000035 * (filtered_force - 2.6), -0.00009, 0.00012)
            else:
                z += np.clip(0.00010 * (filtered_force - 4.5), -approach_step, 0.00025)
        else:
            z -= approach_step
        # Limit compression relative to the observed shell, so a jam cannot
        # wind the position servo down through the gripped part.
        z = max(RIM - SKIRT + PICK_HEIGHT - 0.006, tip[2] + grasp_standoff - 0.0028, z)
        nominal = dst[:2] + frame @ offset
        # Correct elastic hand deflection using only the visible exterior.
        # Both policies track the same visible shroud center at zero search offset.
        align_trim[:] = np.clip(align_trim + np.clip(0.30 * (nominal-tip[:2]),
                                                     -0.0002, 0.0002), -0.0022, 0.0022)
        return np.array([*(nominal + align_trim), z])

    def post(ctx):
        is_scripted = bool(getattr(ctx, "scripted", True))
        if ctx.phase == "above_plug" or (not is_scripted and ctx.step_idx < 40):
            ctx.source_table_load = max(ctx.source_table_load, ctx.pair_forces["plug_table"])
        f = ctx.pair_forces["plug_receptacle"]
        ctx.peak_mate = max(ctx.peak_mate, f)
        ctx.peak_pad = max(ctx.peak_pad, *ctx.pad_forces.values())
        if ctx.butt_seen and not ctx.drop_seen and (ctx.phase == "insert" or not is_scripted):
            ctx.search_loads.append(f)
        if ctx.phase in ("insert", "release", "withdraw") or not is_scripted:
            ctx.min_rim_gap = min(ctx.min_rim_gap, _tool(ctx)[2] - RIM)
        cur_depth = DECK - obj_pos(ctx, "plug")[2]
        if not is_scripted and max(ctx.pad_forces.values(), default=0.0) >= 0.15:
            ctx.depth_before_release = max(ctx.depth_before_release, float(cur_depth))
        if cur_depth < 0.002:
            ctx.butt_force = max(ctx.butt_force, ctx.pair_forces["blade_deck"])
        if ((ctx.phase == "withdraw" or not is_scripted) and _tool(ctx)[2] > RIM + 0.052
                and max(ctx.pad_forces.values()) < 0.1 and cur_depth >= 0.015):
            ctx.release_frames += 1
        else:
            ctx.release_frames = 0
    c.on_post_physics = post

    def level(ctx):
        from .servos import rot_euler
        return rot_euler(*tilt,device=ctx.device) @ rot

    def fixed(name, p, width, steps, speed=0.008, **kw):
        return FrankaWaypoint(name, p, level, width, dwell=steps, max_steps=steps,
                              speed=speed, ori_weight=0.78, **kw)

    def final_pose(ctx):
        return np.array([*(dst[:2] + align_trim + frame @ offset), z])

    def inspect_seat(ctx):
        nonlocal released
        ctx.depth_before_release = DECK - obj_pos(ctx, "plug")[2]
        # Keep load on a stalled plug. Opening on a perched blade lets gravity
        # rock it past the datum and obscures the result of the insertion attempt.
        released = ctx.depth_before_release >= 0.015

    def release_width(ctx):
        return w_open if released else w_hold

    return FrankaWaypointController([
        fixed("above_plug", pick + (0, 0, 0.076), w_open, 65, 0.007),
        fixed("approach", pick, w_open, 52, 0.006),
        fixed("pinch", pick, w_hold, 30, 0.003),
        fixed("lift", pick + (0, 0, 0.058), w_hold, 36, 0.003),
        fixed("transfer", above, w_hold, 100, 0.004),
        fixed("align_shell", align, w_hold, 24, 0.002),
        fixed("insert", insert, w_hold, 420, 0.008, on_enter=start_insert),
        fixed("release", final_pose, release_width, 20, 0.002, on_enter=inspect_seat),
        fixed("withdraw", lambda ctx: np.array([*above[:2], RIM + 0.055]) if released else final_pose(ctx),
              release_width, 48, 0.004),
    ])


def _check(c):
    tip, deck = obj_pos(c, "plug"), obj_pos(c, "deck")
    q = obj_quat_xyzw(c, "plug")
    frame = _axes(-quat_yaw(obj_quat_xyzw(c, "deck")))
    fits = True
    for x, y in PINS:
        for dx in (-BLADE[0]/2, BLADE[0]/2):
            for dy in (-BLADE[1]/2, BLADE[1]/2):
                point = tip + quat_rotate_vec(q, (x+dx, y+dy, 0.002))
                error = frame @ (point[:2] - deck[:2]) - (x,y)
                fits &= bool(np.all(np.abs(error) <= np.array(SLOT)/2 + 0.0001))
    depth = DECK + deck[2] - tip[2]
    err = float(np.linalg.norm(tip[:2] - obj_pos(c, "guide")[:2]))
    up = quat_up_z(q)
    ok = (c.source_table_load > 0.10 and err < 0.0018 and 0.015 <= depth <= STOP_DEPTH + 0.0006
          and fits and up > 0.995 and c.release_frames >= 8 and c.depth_before_release >= 0.015)
    return bool(ok), dict(initial_table_support_peak_n=c.source_table_load, depth_mm=1000*depth, right_station_error_mm=1000*err, up_z=up,
                          blade_inside=fits, released_frames=c.release_frames,
                          pre_release_depth_mm=1000*c.depth_before_release,
                          peak_mate_n=c.peak_mate, peak_butt_n=c.butt_force,
                          peak_jaw_n=c.peak_pad,
                          search_median_n=float(np.median(c.search_loads)) if c.search_loads else None,
                          min_tool_above_rim_mm=1000*c.min_rim_gap,
                          pin_butt=c.butt_seen, pin_drop=c.drop_seen, **c.ep_spec.params)


def task_tac_02_automotive_connector() -> BenchTaskDef:
    return BenchTaskDef(
        task_id="tac_02_automotive_connector", modality="tactile", robot_mode="franka_robotiq",
        title_en="GW-C105 PDU and SSI-320 adapter insertion", title_zh="品字转换插头触觉插接",
        duration_s=27.0, build_entities=_entities, sample_episode=_sample,
        controller_factory=_controller, check_success=_check, audio_meta=TaskAudioMeta(mass_kg=0.048),
        contact_pairs=[("plug_table",("SSI320",),("/Table",)),
                       ("plug_receptacle", ("SSI320",), ("C13TargetBezel", "C13TargetInsert", "GWC105")),
                       ("blade_deck", ("SSI320/Collision/Blade",), ("C13TargetInsert",))],
        video_width=640, video_height=640,
        camera_eye=(0.92, -0.08, 0.43), camera_lookat=(0.49, 0.0, 0.043), camera_fov=48)
