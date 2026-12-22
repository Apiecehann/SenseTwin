"""Score actual sliding under sustained board and tile pressure."""

import math
import numpy as np
import torch
import warp as wp
from .benchmark_scoring import Tracker
from .score_tac import tool
from .task_pose import obj_pos, obj_quat_xyzw
from .task_kit import quat_rotate_vec
from .tac_03_tilt_whiteboard_wipe import INK_X


class Window:
    """Retain the native force vector once per substep for every world."""

    def __init__(self, monitor):
        self.monitor = monitor
        self.samples = []

    def read(self):
        values = self.monitor.read()
        self.samples.append(values.clone())
        return values


def felt(c):
    solver = c.sim.physics_manager._solver
    impedance = wp.to_torch(solver.mjw_model.geom_solimp)
    shapes = (
        "/FeltEraser/Collision/FeltRib",
        "/TiltedWhiteboard/Collision/zone_",
    )
    for i in range(solver.mj_model.ngeom):
        name = solver.mj_model.geom(i).name or ""
        if any(shape in name for shape in shapes):
            impedance[..., i, :3] = impedance.new_tensor(
                (0.30, 0.94, 0.0018)
            )


def axes(c, name):
    q = obj_quat_xyzw(c, name)
    return np.array([quat_rotate_vec(q, v) for v in np.eye(3)])


class Wipe(Tracker):
    def __init__(self, c):
        felt(c)
        self.origin = obj_pos(c, "board")
        self.frame = axes(c, "board")
        self.keys = ["wipe", *(f"zone_{i}" for i in range(4))]
        for key in self.keys:
            monitor = c.pair_monitors[key]
            if not isinstance(monitor, Window):
                c.pair_monitors[key] = Window(monitor)
        c.initial_table_support_n = c.peak_surface = c.peak_pad = (
            c.mean_load
        ) = 0.0
        c.erased = [False] * 4
        c.overpressed_jam = False
        c.zone_runs = [0] * 4
        c.zone_max_runs = [0] * 4
        c.zone_max_physics_runs = [0] * 4
        c.zone_peaks = [0.0] * 4
        c.wipe_forces = []
        c.phase_eraser_positions = {}
        c.stroke_distance = 0.0
        c.peak_surface_phase = ""
        c.housing_height_min = math.inf
        self.last = self.start = None
        self.distance = [0.0] * 4
        self.run = [0] * 4
        self.picked = False

    def before(self, c):
        for key in self.keys:
            c.pair_monitors[key].samples.clear()

    def after(self, c):
        windows = [c.pair_monitors[k].samples for k in self.keys]
        loads = torch.stack([torch.stack(w) for w in windows])
        readings = loads[:, :, c.env_id].cpu().numpy()
        c.mean_load = float(readings[0].mean())
        sole = obj_pos(c, "eraser")
        self.peaks(c, sole)
        offset = self.frame @ (sole - self.origin)
        s = offset[0]
        ds = 0.0 if self.last is None else s - self.last
        self.last = s
        sliding = 0.00005 < ds < 0.004
        if sliding and abs(offset[2]) < 0.002:
            self.stroke(c, s, ds)
        self.zones(c, sole, ds, sliding, readings)

    def zones(self, c, sole, ds, sliding, readings):
        basis = axes(c, "eraser")
        for i, x in enumerate(INK_X):
            covered = self.covers(sole, basis, x)
            self.tile(c, i, ds, sliding and covered, readings)

    def peaks(self, c, sole):
        f = c.pair_forces
        c.phase_eraser_positions.setdefault(c.phase, sole.round(5).tolist())
        if not self.picked:
            c.initial_table_support_n = max(
                c.initial_table_support_n, f["eraser_table"]
            )
        self.picked |= min(f["left_grip"], f["right_grip"]) > 0.1
        if f["wipe"] > c.peak_surface:
            c.peak_surface, c.peak_surface_phase = f["wipe"], c.phase
        c.peak_pad = max([c.peak_pad, *c.pad_forces.values()])
        c.overpressed_jam |= f["wipe"] > 15.0

    def stroke(self, c, s, ds):
        if self.start is None:
            self.start = s - ds
        c.stroke_distance = s - self.start
        c.wipe_forces.append(c.pair_forces["wipe"])
        normal = self.frame[2]
        gap = (tool(c) - self.origin) @ normal / normal[2]
        c.housing_height_min = min(c.housing_height_min, gap)

    def covers(self, sole, basis, x):
        along, across, _ = self.frame
        center = self.origin + x * along - sole
        ends = center + np.array([-0.031 * across, 0.031 * across])
        dx, dy, dz = np.abs(ends @ basis.T).max(axis=0)
        return all((dx < 0.023, dy < 0.054, dz <= 0.0012))

    def tile(self, c, i, ds, sliding, readings):
        load = c.pair_forces[f"zone_{i}"]
        c.zone_peaks[i] = max(c.zone_peaks[i], load)
        local = readings[i + 1]
        sustained = all(
            (
                sliding,
                local.mean() >= 2.2,
                load <= 11.0,
                c.mean_load >= 2.5,
                c.pair_forces["wipe"] <= 10.5,
            )
        )
        if not sustained:
            c.zone_runs[i] = self.run[i] = 0
            self.distance[i] = 0.0
            return
        c.zone_runs[i] += 1
        self.distance[i] += ds
        c.zone_max_runs[i] = max(c.zone_max_runs[i], c.zone_runs[i])
        self.physics(c, i, local, readings[0])
        if all(
            (
                not c.erased[i],
                c.zone_runs[i] >= 4,
                self.run[i] >= 4,
                self.distance[i] >= 0.0015,
            )
        ):
            self.erase(c, i)

    def physics(self, c, i, local, total):
        for tile, board in zip(local, total):
            valid = all((2.2 <= tile <= 11.0, 2.5 <= board <= 10.5))
            self.run[i] = self.run[i] + 1 if valid else 0
            peak = c.zone_max_physics_runs[i]
            c.zone_max_physics_runs[i] = max(peak, self.run[i])

    def erase(self, c, i):
        ink = c.scene[f"ink_{i}"]
        pose = ink.data.root_link_pose_w.torch[[c.env_id], :7].clone()
        pose[0, :3] -= pose.new_tensor(0.004 * self.frame[2])
        ids = torch.tensor([c.env_id], device=c.device)
        ink.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        c.erased[i] = True
