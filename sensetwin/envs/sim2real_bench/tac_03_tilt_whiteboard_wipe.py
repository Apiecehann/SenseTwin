"""Force-regulated felt wiping on a board with four instrumented surface tiles."""
from __future__ import annotations

import math
import os

import numpy as np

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


class _WipeWaypoints(FrankaWaypointController):
    """Ramp the FR3 joint references between Cartesian updates during contact."""

    def __init__(self, waypoints, ctx):
        super().__init__(waypoints)
        self.robot = ctx.servo.robot
        self.index = 0
        self.active = False
        self.steps = round(ctx.dt / ctx.sim.get_physics_dt())
        ctx.on_contact_substep = self.advance

    def step(self, ctx):
        old = self.robot.data.joint_pos_target.torch.clone()
        super().step(ctx)
        self.active = ctx.phase in ("engage", "probe", "conform", "wipe", "unload")
        if self.active:
            self.index = 1
            self.start = old
            self.goal = self.robot.data.joint_pos_target.torch.clone()
            self.robot.set_joint_position_target(self.start.lerp(self.goal, 1 / self.steps))

    def advance(self, ctx, time):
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



def _controller(c):
    mode = os.environ.get("SENSETWIN_TAC_MODE", "tactile_closed_loop")
    if mode not in ("tactile_closed_loop", "blind_no_tactile"):
        raise ValueError(f"Unknown tactile mode {mode!r}")
    closed = mode == "tactile_closed_loop"
    poise_ready(c, [(c.servo, (0.42, -0.20, 0.160), top_down_franka(math.pi / 2, device=c.device), 0.041)],
                steps=180, franka_joint_noise=True)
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


def _statistics(f, in_band):
    if not f.size:
        return [], None, 0.
    bounds = [float(f.min()), float(f.max())]
    return bounds, float(np.median(f)), float(np.mean(in_band))


def _check(c):
    f = np.asarray(c.wipe_forces)
    normal = quat_rotate_vec(obj_quat_xyzw(c, "board"), (0, 0, 1))
    origin = obj_pos(c, "board")
    ink_depth = [float((origin - obj_pos(c, f"ink_{i}")) @ normal * 1000) for i in range(4)]
    hidden = all(abs(d - 4.0) < 0.05 for d in ink_depth)
    in_band = (f >= 2.5) & (f <= 10.5)
    coverage = float(np.mean(c.erased))
    force_range, median, fraction = _statistics(f, in_band)
    return bool(c.initial_table_support_n > 0.1 and coverage >= 0.95 and hidden and not c.overpressed_jam and f.size and in_band.mean() >= 0.95), dict(
        phase_eraser_xyz_m=c.phase_eraser_positions, initial_table_support_n=c.initial_table_support_n, ink_cleared_fraction=coverage, force_window_n=[2.5,10.5],
        erased=c.erased, overpressed_jam=c.overpressed_jam, zone_peak_n=c.zone_peaks,
        sustained_frames=c.zone_max_runs, sustained_physics_steps=c.zone_max_physics_runs,
        peak_surface_n=c.peak_surface, peak_surface_phase=c.peak_surface_phase, peak_jaw_n=c.peak_pad, ink_depth_mm=ink_depth,
        measured_stroke_mm=1000*c.stroke_distance,
        min_tool_above_surface_mm=1000*c.housing_height_min,
        stroke_force_range_n=force_range,
        stroke_force_median_n=median,
        stroke_in_band_fraction=fraction,
        **c.ep_spec.params)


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
