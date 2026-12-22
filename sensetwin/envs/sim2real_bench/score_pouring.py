"""Advance finite-volume parcels from the measured pitcher lip."""

import math

import numpy as np
import torch

from .benchmark_scoring import Tracker
from .task_kit import obj_pos, obj_quat_xyzw, quat_rotate_vec, quat_up_z


def place(c, name, pose, velocity=(0.,) * 6):
    ids = torch.tensor([c.env_id], device=c.device)
    state = torch.tensor([pose], dtype=torch.float32, device=c.device)
    origins = getattr(c.scene, "env_origins", None)
    if origins is not None and not c.scripted:
        state[0, :3] += origins[c.env_id]
    entity = c.scene[name]
    entity.write_root_pose_to_sim_index(root_pose=state, env_ids=ids)
    speed = state.new_tensor([velocity])
    entity.write_root_velocity_to_sim_index(root_velocity=speed, env_ids=ids)
    return state


def outlet(c):
    q = obj_quat_xyzw(c, "kettle")
    return obj_pos(c, "kettle") + quat_rotate_vec(q, (0, .048, .095))


def _park(c, i):
    place(c, f"drop_{i}", [1.8 + i * .025, 0, -.35, 0, 0, 0, 1])


def _depth(c):
    return .004 + len(c.received) * 1.44e-6 / (math.pi * .029**2)


def _surface(c):
    pos = obj_pos(c, "mug")
    pos[2] += _depth(c) if c.received else -.10
    place(c, "liquid_level", [*pos, 0, 0, 0, 1])


def initialize(c):
    c.target_parcels = 15
    c.flow_angle = None
    c.flow_stopped = False
    c.next_parcel = c.ep_spec.params.get("pre_fill_drops", 0)
    c.received = set(range(c.next_parcel))
    c.in_flight = set()
    c.wetting_points = {}
    c.arrivals = 0
    c.arc = {}
    c.flow_samples = {}
    c.next_flow_time = 0.
    c.discharge_times = []
    c.outlet_peak_error_mm = 0.
    c.outlet_offsets = []
    c.rim_clearance = math.inf
    c.release_up = None
    c.phase_frames = {}
    c.pinch_loads = []
    c._water_sub_idx = 0
    c.continuum_water = None
    for i in c.received:
        _park(c, i)
    _surface(c)


def _wet(c, i, rel):
    radial = np.linalg.norm(rel[:2])
    if radial < .029 and .001 < rel[2] < .100:
        c.arc[i] = True
    return all((
        i in c.arc, radial < .032, -.002 < rel[2] < .100,
        rel[2] <= _depth(c) + .007 or c.pair_forces.get(f"wet_{i}", 0) > .0001,
    ))


def _sample(c, i, rel):
    if i >= c.ep_spec.params.get("pre_fill_drops", 0) + 2:
        return
    samples = c.flow_samples.setdefault(str(i), [])
    if len(samples) < 18:
        samples.append(rel.round(4).tolist())


def _advance(c, i):
    rel = obj_pos(c, f"drop_{i}") - obj_pos(c, "mug")
    _sample(c, i, rel)
    if _wet(c, i, rel):
        c.received.add(i)
        c.in_flight.remove(i)
        c.wetting_points[str(i)] = rel.round(4).tolist()
        c.arrivals += 1
        _park(c, i)
        _surface(c)


def _emit(c, lip, delta, up):
    place(c, f"drop_{c.next_parcel}",
          [*(lip + [0, .002, -.009]), 0, 0, 0, 1],
          (0, .018, -.16, 0, 0, 0))
    c.outlet_offsets.append((delta * 1000).round(1).tolist())
    error = 1000 * np.linalg.norm(delta[:2])
    c.outlet_peak_error_mm = max(c.outlet_peak_error_mm, error)
    _record(c, up)


def _record(c, up):
    if c.flow_angle is None:
        c.flow_angle = min(96., math.degrees(math.acos(np.clip(up,-1,1))) + 2)
    if len(c.discharge_times) == 3:
        c.phase_frames["pour_stream"] = c.step_idx
    c.in_flight.add(c.next_parcel)
    c.next_parcel += 1
    c.discharge_times.append(round(c.time_s, 4))
    _schedule(c)


def _schedule(c):
    slow = len(c.received) >= c.target_parcels - 3
    c.next_flow_time = c.time_s + (.20 if slow else .095)


def _flow(c):
    c.phase_frames.setdefault(c.phase, c.step_idx)
    lip = outlet(c)
    delta = lip - obj_pos(c, "mug")
    if np.linalg.norm(delta[:2]) <= .036:
        c.rim_clearance = min(c.rim_clearance, delta[2] - .118)
    up = quat_up_z(obj_quat_xyzw(c, "kettle"))
    c.flow_stopped = bool(c.discharge_times) and up > .14
    if all((up <= .14, c.next_parcel < 18, c.time_s >= c.next_flow_time)):
        _emit(c, lip, delta, up)


class Pouring(Tracker):
    def __init__(self, c):
        if not c.scripted:
            initialize(c)

    def contact(self, c, time):
        if c.continuum_water is not None and c._water_sub_idx == 6:
            c.continuum_water.step_and_render(c)
        c._water_sub_idx = (c._water_sub_idx + 1) % 8
        for i in tuple(c.in_flight):
            _advance(c, i)

    def after(self, c):
        _flow(c)
        if c.arrivals:
            c.emit(.0015 * c.arrivals, "water_inflow")
            c.custom_activity = .85
            c.custom_speed = .2
            c.arrivals = 0
        depth = len(c.received) * 1.44e-6 / (math.pi * .032**2)
        hz = 343 / (4 * (.110 - depth + .6 * .029))
        c.fill_fraction = float(np.clip((hz - 670) / 65, 0, 1))
