"""Measured half-open friction activity without synthetic release."""
from __future__ import annotations

import heapq
import numpy as np

N_ON = 0.0
V_ON = 0.0
P_ON = 0.0
RELEASE_S = 0.0  # Compatibility sentinel; no release is synthesized.


def row_tracks(chunk, start_sample, stop_sample, sr):
    """Accumulate interval-aligned pair rows without future information."""
    count = stop_sample - start_sample
    tracks = {name: np.zeros(count) for name in ("P", "N", "v")}
    tracks["F"] = np.zeros((count, 3))
    tracks["cutoff"] = np.zeros(count)
    starts, ends = _track_events(chunk, start_sample, stop_sample, sr)
    _expand_events(tracks, starts, ends)
    for row in chunk.rows:
        first, last = _row_bounds(row, start_sample, stop_sample, sr)
        if last > first:
            section = slice(first - start_sample, last - start_sample)
            tracks["cutoff"][section] = getattr(row, "texture_cutoff_hz", 0)
    return tracks


def position_track(chunk, start_sample, stop_sample, sr):
    """Sample measured positions and extend endpoint poses for context."""
    count = stop_sample - start_sample
    positions = np.zeros((count, 3))
    rows = sorted(chunk.rows, key=lambda row: row.start_s)
    for row in rows:
        first, last = _row_bounds(row, start_sample, stop_sample, sr)
        if last <= first:
            continue
        section = slice(first - start_sample, last - start_sample)
        positions[section] = row.position_world_m
    _extend_positions(positions, rows, start_sample, stop_sample, sr)
    return positions


def _extend_positions(positions, rows, start, stop, sr):
    if not len(positions) or not rows:
        return
    first, _ = _row_bounds(rows[0], start, stop, sr)
    last, _ = _row_bounds(rows[-1], start, stop, sr)
    before = max(0, first - start)
    after = max(0, stop - last)
    positions[:before] = rows[0].position_world_m
    if after:
        positions[-after:] = rows[-1].position_world_m


def _track_events(chunk, start, stop, sr):
    starts, ends = {}, {}
    for row in chunk.rows:
        first, last = _row_bounds(row, start, stop, sr)
        if last <= first:
            continue
        values = _row_values(row)
        starts.setdefault(first - start, []).append((last - start, values))
        ends.setdefault(last - start, []).append(values)
    return starts, ends


def _row_bounds(row, start, stop, sr):
    row_start = float(getattr(row, "start_s", 0.0))
    row_end = float(getattr(row, "end_s", row_start))
    first = max(start, int(np.ceil(row_start * sr - 1.e-9)))
    last = min(stop, int(np.ceil(row_end * sr - 1.e-9)))
    return first, last


def _row_values(row):
    normal = float(row.normal_load_n)
    force = np.asarray(row.tangential_force_world_n)
    power = float(row.power_w)
    speed = float(row.slip_speed_m_s)
    return normal, force, power, speed


def _expand_events(tracks, starts, ends):
    positions = sorted(set(starts) | set(ends) | {len(tracks["P"])})
    normal = power = 0.0
    force = np.zeros(3)
    speeds = []
    for first, last in zip(positions, positions[1:]):
        normal, force, power = _end_events(
            ends.get(first, ()), normal, force, power)
        normal, force, power = _start_events(
            starts.get(first, ()), speeds, normal, force, power)
        _fill_tracks(tracks, first, last, normal, force, power, speeds)


def _end_events(events, normal, force, power):
    for load, vector, watts, _ in events:
        normal -= load
        force = force - vector
        power -= watts
    return normal, force, power


def _start_events(events, speeds, normal, force, power):
    for last, values in events:
        normal += values[0]
        force = force + values[1]
        power += values[2]
        heapq.heappush(speeds, (-values[3], last))
    return normal, force, power


def _fill_tracks(tracks, first, last, normal, force, power, speeds):
    while speeds and speeds[0][1] <= first:
        heapq.heappop(speeds)
    section = slice(first, last)
    tracks["N"][section] = normal
    tracks["F"][section] = force
    tracks["P"][section] = power
    tracks["v"][section] = _top_speed(speeds)


def _top_speed(speeds):
    return -speeds[0][0] if speeds else 0.0


def activity_mask(tracks, *, grip_no_slip=False, state=None):
    """Require positive measured work, load, traction and slip."""
    del grip_no_slip, state
    return ((tracks["P"] > P_ON) & (tracks["N"] > N_ON)
            & (tracks["v"] > V_ON)
            & (np.linalg.norm(tracks["F"], axis=1) > 0.0))


def row_activity_metrics(rows, sr=48000, state=None):
    """Accumulate measured work; inactive rows add no held samples."""
    del state
    result = {"active_samples": 0.0, "captured_work_j": 0.0,
              "allowance_work_j": 0.0}
    for row in sorted(rows, key=lambda item: (item.start_s, item.end_s)):
        _metric_row(row, sr, result)
    result["active_samples"] = int(round(result["active_samples"]))
    return result


def _metric_row(row, sr, result):
    duration = max(0.0, float(row.end_s) - float(row.start_s))
    on = _row_on(row)
    active_s = duration if on else 0.0
    power = max(0.0, float(row.power_w))
    result["active_samples"] += active_s * sr
    result["captured_work_j"] += power * active_s
    result["allowance_work_j"] += power * duration


def angular_active(row, floor=0.0):
    """Only the speed of a powered angular channel counts as motion."""
    return any(getattr(row, kind + "_power_w", 0) > floor and
               getattr(row, kind + "_speed_rad_s", 0) > 0
               for kind in ("rolling", "spin"))


def _row_on(row):
    if angular_active(row):
        return row.normal_load_n > N_ON
    force = np.linalg.norm(row.tangential_force_world_n)
    return (row.normal_load_n > N_ON and row.slip_speed_m_s > V_ON
            and row.power_w > P_ON and force > 0.0)
