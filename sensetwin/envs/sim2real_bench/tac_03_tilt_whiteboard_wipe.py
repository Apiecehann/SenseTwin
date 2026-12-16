"""Force-regulated felt wiping on a board with four instrumented surface tiles."""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from .tac03_board_geometry import board_details, eraser_details

from sensetwin.envs.sim2real_bench.harness import BenchTaskDef, TaskAudioMeta
from sensetwin.envs.sim2real_bench.mesh_kit import MeshAsset
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec, pose7_from_pos_quat, sample_arm_joint_noise
from sensetwin.envs.sim2real_bench.servos import top_down_franka
from sensetwin.sim.backends import RigidBodyMaterialBaseCfg
from sensetwin.sim.backends.newton_materials import bind_materials
from sensetwin.envs.sim2real_bench.task_kit import (
    poise_ready, FrankaWaypoint, FrankaWaypointController, euler_quat, obj_pos,
    obj_quat_xyzw, quat_rotate_vec, rigid_cfg,
)


BOARD = np.array([0.50, 0.02, 0.031])
ERASER_START = (0.44, -0.274, 0.00005)
INK_X = np.array([-0.057, -0.019, 0.019, 0.057])
# Tile seams are halfway between marks. The outer tiles extend to the frame.
EDGES = (-0.146, -0.038, 0.0, 0.038, 0.146)
TOOL_HEIGHT = 0.0365  # upper shell grip keeps the sensor housing clear of the felt
STROKE_STEPS = 545
RAMP_STEPS = 30


class _LoadWindow:
    """Retain the eight real physics readings underlying a harness peak."""

    def __init__(self, monitor, sample):
        self.monitor = monitor
        self.sample = sample
        self.samples = []
        self.after_sample = None

    def read(self):
        value, force = self.sample()
        self.samples.append(force)
        if self.after_sample is not None:
            self.after_sample(force)
        return value


class _WipeWaypoints(FrankaWaypointController):
    """Ramp the FR3 joint references between Cartesian updates during contact."""

    def __init__(self, waypoints, ctx):
        super().__init__(waypoints)
        self.robot = ctx.servo.robot
        self.index = 0
        self.active = False
        self.steps = round(ctx.dt / ctx.sim.get_physics_dt())
        ctx.pair_monitors["wipe"].after_sample = self.advance

    def step(self, ctx):
        old = self.robot.data.joint_pos_target.torch.clone()
        super().step(ctx)
        self.active = ctx.phase in ("engage", "probe", "conform", "wipe", "unload")
        if self.active:
            self.index = 1
            self.start = old
            self.goal = self.robot.data.joint_pos_target.torch.clone()
            self.robot.set_joint_position_target(self.start.lerp(self.goal, 1 / self.steps))

    def advance(self, _force):
        if self.active and self.index < self.steps:
            self.index += 1
            command = self.start.lerp(self.goal, self.index / self.steps)
            self.robot.set_joint_position_target(command)
            self.robot.write_data_to_sim()


def _assets():
    board = MeshAsset("TiltedWhiteboard", kinematic=True)
    stand = MeshAsset("BoardStand", kinematic=True)
    board_details(board, stand)

    eraser = MeshAsset("FeltEraser", mass_kg=0.055)
    eraser_details(eraser)

    assets = dict(board=board, stand=stand, eraser=eraser)
    for i, x in enumerate(INK_X):
        width = EDGES[i + 1] - EDGES[i]
        center = (EDGES[i + 1] + EDGES[i]) / 2
        board.add_col_box(f"zone_{i}", (center, 0, -0.0025), (width, 0.412, 0.005))
        ink = MeshAsset(f"Ink{i}", kinematic=True)
        ink_mat = ink.mat("DryEraseBlue", (0.018, 0.057, 0.23), roughness=0.77)
        ys = np.linspace(-0.031, 0.031, 28)
        pts = [(0.0022 * math.sin(85*y + i), y, 0.00016) for y in ys]
        ink.add_tube_sweep("DryEraseStroke", pts, 0.00082, ink_mat, segments=12)
        # Give the visual marker a rigid actor below the board's backing.
        ink.add_col_box("BuriedAnchor", (0, 0, -0.014), (0.001, 0.001, 0.001))
        assets[f"ink_{i}"] = ink
    return assets


def _poses(angle, yaw):
    # Board local +X runs uphill. Its low frame edge and the U crossbar touch the felt.
    a = math.radians(angle)
    q = euler_quat(ry=-a, rz=yaw)
    origin = np.array([*BOARD[:2], .150*abs(math.sin(a))+.008*math.cos(a)])
    tangent = quat_rotate_vec(q,(1,0,0))
    pivot = origin + quat_rotate_vec(q,(0,0,-.004))
    slope = math.asin((pivot[2]-.0033)/.170)
    stand_yaw = yaw if angle > 0 else yaw + math.pi
    poses = {"board":pose7_from_pos_quat(origin,q),
             "stand":pose7_from_pos_quat(pivot,euler_quat(ry=slope,rz=stand_yaw))}
    for i,x in enumerate(INK_X):
        poses[f"ink_{i}"] = pose7_from_pos_quat(origin+x*tangent,q)
    return poses


def _entities():
    # The compliant Xense face forms a finite contact patch on the ABS shell.
    # Its torsional friction resists rotation while the felt sole stays free.
    patch = {"priority": 1, "condim": 4, "mu": 1.05, "mu_torsional": .0045}
    bind_materials({"*/FeltEraser/Collision/Grip*": patch,
                    "*/FeltEraser/Collision/ShellBase*": patch})
    poses = _poses(7.0, 0)
    poses["eraser"] = pose7_from_pos_quat(ERASER_START, (0, 0, 0, 1))
    entities = {}
    for k, a in _assets().items():
        cfg = rigid_cfg(a.root_name, a.export("tac03_" + k), tuple(poses[k][:3]),
                        rot=tuple(poses[k][3:]), kinematic=k != "eraser")
        if k in ("board", "eraser"):
            cfg.spawn.physics_material = RigidBodyMaterialBaseCfg(static_friction=0.23, dynamic_friction=0.19)
        entities[k] = cfg
    return entities


def _sample(rng, variant_id, seed):
    angle = float(rng.choice((-1, 1)) * rng.uniform(6.0, 10.0))
    yaw = math.radians(float(rng.uniform(-5, 5)))
    return EpisodeSpec(seed=seed, variant_id=variant_id, entity_poses=_poses(angle, yaw),
                       robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.008),
                       params={"tilt_deg": angle, "stand_azimuth_deg": math.degrees(yaw)})



def _monitor(c):
    # Ground truth in this observer is solely for scoring and moving visual ink.
    origin = obj_pos(c, "board")
    q = obj_quat_xyzw(c, "board")
    tangent = quat_rotate_vec(q, (1, 0, 0))
    normal = quat_rotate_vec(q, (0, 0, 1))
    across = quat_rotate_vec(q, (0, 1, 0))
    keys = ("wipe", "zone_0", "zone_1", "zone_2", "zone_3")
    # Keep the full per-environment readings on Newton's device. Only the
    # five scalar peaks needed for the Python scorer cross to the host.
    native = [getattr(c.pair_monitors[key], "monitor", c.pair_monitors[key]) for key in keys]
    unread = set()
    values = None
    peaks = None
    def sample(index):
        nonlocal values, peaks
        if index not in unread:
            values = torch.stack([sensor.read().clone() for sensor in native]).detach()
            peaks = values.reshape(len(keys), -1).amax(dim=1).tolist()
            unread.update(range(len(keys)))
        unread.remove(index)
        return values[index], peaks[index]
    loads = {key: _LoadWindow(native[i], lambda i=i: sample(i)) for i, key in enumerate(keys)}
    c.pair_monitors.update(loads)
    c.initial_table_support_n = 0.0
    c.erased = [False] * 4
    c.overpressed_jam = False
    c.zone_runs = [0] * 4
    c.zone_max_runs = [0] * 4
    c.zone_max_physics_runs = [0] * 4
    c.zone_peaks = [0.] * 4
    c.wipe_forces = []
    c.phase_eraser_positions = {}
    c.mean_load = 0.
    c.stroke_start_s = None
    c.stroke_distance = 0.
    c.peak_pad = 0.
    c.peak_surface = 0.
    c.peak_surface_phase = ""
    c.housing_height_min = math.inf
    last_s = None
    distance = [0.] * 4
    physics_run = [0] * 4

    def post(ctx):
        nonlocal last_s
        is_scripted = bool(getattr(ctx, "scripted", True))
        if ctx.phase not in ctx.phase_eraser_positions:
            ctx.phase_eraser_positions[ctx.phase] = obj_pos(ctx, "eraser").round(5).tolist()
        if ctx.phase == "above_eraser" or (not is_scripted and ctx.step_idx < 40):
            ctx.initial_table_support_n = max(ctx.initial_table_support_n, ctx.pair_forces["eraser_table"])
        f = ctx.pair_forces["wipe"]
        ctx.mean_load = float(np.mean(loads["wipe"].samples)) if loads["wipe"].samples else float(f)
        if f > ctx.peak_surface:
            ctx.peak_surface, ctx.peak_surface_phase = f, ctx.phase
        ctx.peak_pad = max(ctx.peak_pad, *ctx.pad_forces.values())
        ctx.overpressed_jam |= f > 15.0
        sole = obj_pos(ctx, "eraser")
        eq = obj_quat_xyzw(ctx, "eraser")
        ex, ey, ez = (quat_rotate_vec(eq, v) for v in np.eye(3))
        s = float((sole - origin) @ tangent)
        ds = s - last_s if last_s is not None else 0
        last_s = s
        if ctx.phase == "wipe" or (not is_scripted and f >= 1.5 and 0.00005 < ds < 0.004):
            if ctx.stroke_start_s is None:
                ctx.stroke_start_s = s - ds
            ctx.stroke_distance = s - ctx.stroke_start_s
            ctx.wipe_forces.append(f)
            ctx.substep_forces = tuple(loads["wipe"].samples)
            tool = ctx.servo.tool_pos()[0].detach().cpu().numpy()
            plane_z = origin[2] - normal[:2] @ (tool[:2] - origin[:2]) / normal[2]
            ctx.housing_height_min = min(ctx.housing_height_min, tool[2] - plane_z)
        for i, x in enumerate(INK_X):
            load = ctx.pair_forces[f"zone_{i}"]
            ctx.zone_peaks[i] = max(ctx.zone_peaks[i], load)
            # The entire 62-mm ink line must be underneath the 92-mm felt.
            endpoints = origin + x * tangent + np.array([-0.031*across, 0.031*across]) - sole
            covers = (max(abs(endpoints @ ex)) < 0.023 and max(abs(endpoints @ ey)) < 0.054
                      and max(abs(endpoints @ ez)) <= 0.0012)
            sliding = 0.00005 < ds < 0.004 and (ctx.phase == "wipe" or not is_scripted)
            zone_samples = loads[f"zone_{i}"].samples
            sustained = (2.2 <= np.mean(zone_samples) and load <= 11.0
                         and ctx.mean_load >= 2.5 and f <= 10.5)
            if covers and sliding and sustained:
                ctx.zone_runs[i] += 1
                distance[i] += ds
                for local, total in zip(zone_samples, loads["wipe"].samples):
                    if 2.2 <= local <= 11.0 and 2.5 <= total <= 10.5:
                        physics_run[i] += 1
                    else:
                        physics_run[i] = 0
                    ctx.zone_max_physics_runs[i] = max(ctx.zone_max_physics_runs[i], physics_run[i])
            else:
                ctx.zone_runs[i] = 0
                physics_run[i] = 0
                distance[i] = 0
            ctx.zone_max_runs[i] = max(ctx.zone_max_runs[i], ctx.zone_runs[i])
            if (not ctx.erased[i] and ctx.zone_runs[i] >= 4 and physics_run[i] >= 4
                    and distance[i] >= 0.0015):
                ink = ctx.scene[f"ink_{i}"]
                pose = ink.data.root_link_pose_w.torch[0:1, :7].clone()
                pose[0, :3] -= pose.new_tensor(0.004 * normal)
                ink.write_root_pose_to_sim(pose)
                ctx.erased[i] = True
        for window in loads.values():
            window.samples.clear()
    c.on_post_physics = post


def _controller(c):
    # The felt first yields at the surface, then stiffens as its nap is
    # compressed. This contact law applies to the real sole/zone geoms.
    import mujoco
    import warp as wp
    solver = c.sim.physics_manager._solver
    impedance = wp.to_torch(solver.mjw_model.geom_solimp)
    for i in range(solver.mj_model.ngeom):
        name = mujoco.mj_id2name(solver.mj_model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if "/FeltEraser/Collision/FeltRib" in name or "/TiltedWhiteboard/Collision/zone_" in name:
            impedance[..., i, :3] = impedance.new_tensor((0.30, 0.94, 0.0018))
    mode = os.environ.get("SENSETWIN_TAC_MODE", "tactile_closed_loop")
    if mode not in ("tactile_closed_loop", "blind_no_tactile"):
        raise ValueError(f"Unknown tactile mode {mode!r}")
    closed = mode == "tactile_closed_loop"
    poise_ready(c, [(c.servo, (0.42, -0.20, 0.160), top_down_franka(math.pi / 2, device=c.device), 0.041)],
                steps=180, franka_joint_noise=True)
    _monitor(c)
    angle = 0.
    transfer_start = 999999
    def rot(ctx):
        # Skew the long felt ribs across the tile seams during transfer.
        # Consecutive points along a rib then cross each seam progressively.
        skew = math.radians(9)*float(np.clip((ctx.step_idx-transfer_start)/110,0,1))
        return top_down_franka(math.pi/2 + skew, pitch=-angle, device=ctx.device)
    pick = obj_pos(c, "eraser") + (0, 0, TOOL_HEIGHT)
    start = BOARD + (-0.075, 0, TOOL_HEIGHT + 0.033)
    w_open = .041
    width = w_open
    def w_hold(ctx):
        nonlocal width
        if not closed:
            return .0215
        left, right = (ctx.pair_forces[k] for k in ("left_grip","right_grip"))
        load = max(left,right) if max(left,right) > 8 else min(left,right)
        width = float(np.clip(width + np.clip(.000045*(load-5.5),-.00035,.00018),.016,.041))
        return width
    z = start[2]
    stroke_start = 0
    probe1_z = 0.
    slope = 0.
    probe_step = 0
    probe_span = 0.020

    def regulate(ctx, dx=0.):
        nonlocal z
        if closed:
            peak = ctx.pair_forces["wipe"]
            f = 0.75 * ctx.mean_load + 0.25 * peak
            gain = 0.000042 if f > 0 or ctx.phase != "engage" else 0.00012
            if ctx.phase == "wipe":
                gain = 0.000018
            down = 0.00012 if ctx.phase == "engage" else 0.00023
            # Allow the felt to settle under a light preload while measuring slope.
            # A transient peak during first contact needs relief before a full-step mean rises.
            target = 6.1 if ctx.phase == "wipe" else 4.1
            relief = 0. if ctx.phase == "wipe" else .000035 * max(0., peak - 7.)
            z += slope * dx + float(np.clip(gain * (f - target) + relief, -down, .00045))
        else:
            z = max(BOARD[2] + TOOL_HEIGHT - 0.001, z - 0.00050)
        # Travel envelope includes both slope signs and all height offsets.
        z = float(np.clip(z, BOARD[2] + 0.004, start[2]))
        return z

    def engage(ctx):
        return [start[0] + probe_span, start[1], regulate(ctx)]

    def begin_probe(ctx):
        nonlocal probe_step, probe1_z
        probe_step = ctx.step_idx
        probe1_z = float(ctx.servo.tool_pos()[0, 2].item())

    def probe(ctx):
        u = min(1., (ctx.step_idx - probe_step + 1) / 75)
        return [start[0] + probe_span * (1-u), start[1], regulate(ctx)]

    def fit_slope(ctx):
        nonlocal slope
        if closed:
            probe2_z = float(ctx.servo.tool_pos()[0, 2].item())
            slope = float(np.clip((probe1_z - probe2_z) / probe_span, -0.18, 0.18))

    def conform(ctx):
        nonlocal angle
        angle += np.clip(math.atan(slope) - angle, -0.002, 0.002)
        return [*start[:2], regulate(ctx)]

    def begin(ctx):
        nonlocal stroke_start
        stroke_start = ctx.step_idx

    def swipe(ctx):
        # Trapezoidal tangential velocity with symmetric acceleration ramps.
        # Pass the actual horizontal increment to the force controller.
        def distance(t):
            v = 0.150 / (STROKE_STEPS - RAMP_STEPS)
            if t < RAMP_STEPS:
                return 0.5 * v * t*t / RAMP_STEPS
            if t > STROKE_STEPS - RAMP_STEPS:
                return 0.150 - 0.5 * v * (STROKE_STEPS-t)**2 / RAMP_STEPS
            return v * (t - 0.5 * RAMP_STEPS)
        t = min(STROKE_STEPS, ctx.step_idx - stroke_start + 1)
        x = distance(t)
        return (start[0] + x, start[1], regulate(ctx, x-distance(t-1)))

    def fixed(name, p, width, steps, speed=0.008, **kw):
        return FrankaWaypoint(name, p, rot, width, dwell=steps, max_steps=steps,
                              speed=speed, ori_weight=0.78, **kw)

    def transport(name, destination, width, steps):
        # A shallow shell can pivot in the jaws under an abrupt lateral step.
        # Come to rest above the board before beginning the vertical approach.
        initial = target = None
        first = 0

        def enter(ctx):
            nonlocal initial, first, target, transfer_start
            if name == "transfer":
                transfer_start = ctx.step_idx
            initial = ctx.servo.tool_pos()[0].detach().cpu().numpy().copy()
            target = destination(initial) if callable(destination) else destination
            first = ctx.step_idx

        def interpolate(ctx):
            t = min(1., (ctx.step_idx-first+1) / (steps-25))
            weight = t**3*(10.+t*(-15.+6.*t))
            return initial + weight*(target-initial)

        return fixed(name, interpolate, width, steps, .008, on_enter=enter)

    return _WipeWaypoints([
        fixed("above_eraser", pick + (0, 0, 0.085), w_open, 125, 0.007),
        fixed("approach", pick, w_open, 85, 0.003),
        fixed("pinch", pick, w_hold, 100, 0.003),
        transport("lift", pick + (0, 0, 0.062), w_hold, 90),
        transport("transfer", start + (probe_span, 0, .015), w_hold, 155),
        transport("vertical_approach", start + (probe_span, 0, 0), w_hold, 70),
        fixed("engage", engage, w_hold, 440, 0.003),
        fixed("probe", probe, w_hold, 103, 0.008, on_enter=begin_probe),
        fixed("conform", conform, w_hold, 110, 0.008, on_enter=fit_slope),
        fixed("wipe", swipe, w_hold, STROKE_STEPS, 0.016, on_enter=begin),
        # Unload the felt along the measured board normal before moving back across it.
        transport("unload", lambda p: p + 0.018*np.array([-math.sin(angle), 0., math.cos(angle)]),
                  w_hold, 55),
        transport("lift_clear", start + (0.068, 0, 0.022), w_hold, 70),
    ], c)


def _check(c):
    f = np.asarray(c.wipe_forces)
    normal = quat_rotate_vec(obj_quat_xyzw(c, "board"), (0, 0, 1))
    origin = obj_pos(c, "board")
    ink_depth = [float((origin - obj_pos(c, f"ink_{i}")) @ normal * 1000) for i in range(4)]
    hidden = all(abs(d - 4.0) < 0.05 for d in ink_depth)
    in_band = (f >= 2.5) & (f <= 10.5)
    coverage = float(np.mean(c.erased))
    return bool(c.initial_table_support_n > 0.1 and coverage >= 0.95 and hidden and not c.overpressed_jam and f.size and in_band.mean() >= 0.95), dict(
        phase_eraser_xyz_m=c.phase_eraser_positions, initial_table_support_n=c.initial_table_support_n, ink_cleared_fraction=coverage, force_window_n=[2.5,10.5],
        erased=c.erased, overpressed_jam=c.overpressed_jam, zone_peak_n=c.zone_peaks,
        sustained_frames=c.zone_max_runs, sustained_physics_steps=c.zone_max_physics_runs,
        peak_surface_n=c.peak_surface, peak_surface_phase=c.peak_surface_phase, peak_jaw_n=c.peak_pad, ink_depth_mm=ink_depth,
        measured_stroke_mm=1000*c.stroke_distance,
        min_tool_above_surface_mm=1000*c.housing_height_min if math.isfinite(c.housing_height_min) else None,
        stroke_force_range_n=[float(f.min()), float(f.max())] if f.size else [0.0, 0.0],
        stroke_force_median_n=float(np.median(f)) if f.size else 0.0,
        stroke_in_band_fraction=float(np.mean(in_band)) if f.size else 0.0, **c.ep_spec.params)


def task_tac_03_tilt_whiteboard_wipe() -> BenchTaskDef:
    pair = ("FeltEraser",)
    zones = tuple(f"TiltedWhiteboard/Collision/zone_{i}" for i in range(4))
    return BenchTaskDef(
        task_id="tac_03_tilt_whiteboard_wipe", modality="tactile", robot_mode="franka_robotiq",
        title_en="Constant-force tilted whiteboard wiping", title_zh="倾斜白板恒力擦拭",
        duration_s=65.0, build_entities=_entities, sample_episode=_sample,
        controller_factory=_controller, check_success=_check, audio_meta=TaskAudioMeta(mass_kg=0.055),
        contact_pairs=[("left_grip",("/left_pad/",),pair),("right_grip",("/right_pad/",),pair),
                       ("eraser_table",pair,("/Table",)),("wipe", pair, ("TiltedWhiteboard",))]
                      + [(f"zone_{i}", pair, (zone,)) for i, zone in enumerate(zones)],
        video_width=640, video_height=640,
        camera_eye=(1.025,-0.16,0.54), camera_lookat=(.48,-.045,.040), camera_fov=53)
