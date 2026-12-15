"""Measured friction activity gates with causal half-threshold release."""
from __future__ import annotations

import heapq
import numpy as np

N_ON = 1.0e-6
V_ON = 1.0e-4
P_ON = 1.0e-8
RELEASE_S = 0.020


def row_tracks(chunk, start_sample, stop_sample, sr):
    """Accumulate interval-aligned pair rows without future information."""
    count = stop_sample - start_sample
    tracks = {name: np.zeros(count) for name in ("P", "N", "v")}
    tracks["F"] = np.zeros((count, 3))
    starts, ends = _track_events(chunk, start_sample, stop_sample, sr)
    _expand_events(tracks, starts, ends)
    return tracks


def position_track(chunk, start_sample, stop_sample, sr):
    """Sample measured source positions on the same interval grid."""
    positions = np.zeros((stop_sample - start_sample, 3))
    for row in chunk.rows:
        first, last = _row_bounds(row, start_sample, stop_sample, sr)
        if last > first:
            section = slice(first - start_sample, last - start_sample)
            positions[section] = row.position_world_m
    return positions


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
    normal = _number(row, "normal_load_n")
    force = np.asarray(
        getattr(row, "tangential_force_world_n", (0, 0, 0)))
    power = _number(row, "power_w")
    speed = _number(row, "slip_speed_m_s")
    return normal, force, power, speed


def _number(row, name):
    return float(getattr(row, name, 0.0) or 0.0)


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


def activity_mask(tracks, *, grip_no_slip=False, release_samples=960,
                   state=None):
    """Exact silence at P=F=0; all three thresholds must turn excitation on."""
    p, n, v = tracks["P"], tracks["N"], tracks["v"]
    force = np.linalg.norm(tracks["F"], axis=1)
    powered = p >= P_ON
    on = powered & (n >= N_ON) & (v >= V_ON)
    if grip_no_slip:
        on[:] = False
    off = (p < 0.5 * P_ON) | (n < 0.5 * N_ON) | (v < 0.5 * V_ON) | ~powered
    return _release_mask(on, off, release_samples, state)


def hold_excitation(tracks, mask, on, state):
    """Hold the last active excitation throughout causal release samples."""
    held = mask & ~on
    last = _last_active(on)
    result = {name: _hold_array(
        values, held, last, state, name) for name, values in tracks.items()}
    return result, held


def hold_pressure(values, mask, on, state):
    """Hold source pressure, including across consecutive render windows."""
    held = mask & ~on
    return _hold_array(values, held, _last_active(on), state,
                       "pressure"), held


def _last_active(on):
    positions = np.arange(len(on))
    return np.maximum.accumulate(np.where(on, positions, -1))


def _hold_array(values, held, last, state, name):
    result = values.copy()
    if np.any(held):
        _fill_held(result, held, last, state.get(name))
    active = np.flatnonzero(last >= 0)
    if len(active):
        state[name] = values[last[active[-1]]].copy()
    return result


def _fill_held(values, held, last, previous):
    known = held & (last >= 0)
    values[known] = values[last[known]]
    if previous is not None:
        values[held & (last < 0)] = previous


def row_activity_metrics(rows, sr=48000, state=None):
    """Accumulate row work and activity with persistent release state."""
    state = {"active": False, "release_left": 0.0} if state is None else state
    result = {"active_samples": 0.0, "captured_work_j": 0.0,
              "allowance_work_j": 0.0}
    for row in sorted(rows, key=lambda item: (item.start_s, item.end_s)):
        _metric_row(row, sr, state, result)
    result["active_samples"] = int(round(result["active_samples"]))
    return result


def _metric_row(row, sr, state, result):
    duration = max(0.0, float(row.end_s) - float(row.start_s))
    on = _row_on(row)
    off = _row_off(row)
    active_s = _metric_active_s(state, on, off, duration, sr)
    power = max(0.0, float(getattr(row, "power_w", 0.0) or 0.0))
    result["active_samples"] += active_s * sr
    result["captured_work_j"] += power * active_s
    result["allowance_work_j"] += power * duration


def _row_on(row):
    return (float(row.normal_load_n) >= N_ON
            and float(row.slip_speed_m_s) >= V_ON
            and float(row.power_w) >= P_ON)


def _row_off(row):
    return (float(row.normal_load_n) < 0.5 * N_ON
            or float(row.slip_speed_m_s) < 0.5 * V_ON
            or float(row.power_w) < 0.5 * P_ON)


def _metric_active_s(state, on, off, duration, sr):
    if on:
        return _metric_on(state, duration)
    if not state["active"]:
        return 0.0
    return _metric_held(state, off, duration, sr)


def _metric_on(state, duration):
    state.update(active=True, release_left=0.0)
    return duration


def _metric_held(state, off, duration, sr):
    if state["release_left"] > 0.0:
        return _consume_release(state, duration, sr)
    return _begin_release(state, off, duration, sr)


def _begin_release(state, off, duration, sr):
    if not off:
        return duration
    state["release_left"] = RELEASE_S * sr
    return _consume_release(state, duration, sr)


def _consume_release(state, duration, sr):
    held = min(duration, state["release_left"] / sr)
    state["release_left"] -= held * sr
    if state["release_left"] <= 0.0:
        state["active"] = False
    return held


def _release_mask(on, off, release_samples, state):
    state = {} if state is None else state
    mask = np.zeros(len(on), dtype=bool)
    active = state.get("active", False)
    release_left = state.get("release_left", 0)
    for index, (start, stop) in enumerate(zip(on, off)):
        active, release_left, mask[index] = _gate_sample(
            bool(start), bool(stop), active, release_left, release_samples)
    state.update(active=active, release_left=release_left)
    return mask


def _gate_sample(on, off, active, release_left, release_samples):
    if on:
        return True, 0, True
    return _held_gate(off, active, release_left, release_samples)


def _held_gate(off, active, release_left, release_samples):
    if not active:
        return False, 0, False
    if _gate_open(off, release_left):
        return True, 0, True
    return _releasing_gate(release_left, release_samples)


def _gate_open(off, release_left):
    return release_left == 0 and not off


def _releasing_gate(release_left, release_samples):
    release_left = _start_release(release_left, release_samples) - 1
    return release_left > 0, release_left, True


def _start_release(release_left, release_samples):
    return release_left if release_left else release_samples


def pair_mode(evidence):
    """Only explicit no-slip evidence silences a finger/specimen pair."""
    members = {evidence.member_a, evidence.member_b}
    return "finger_specimen" if _finger_specimen(members) else "free"


def _finger_specimen(members):
    finger = _has_member(members, "finger")
    specimen = _has_member(members, "specimen")
    return finger and specimen


def _has_member(members, text):
    return any(text in member.lower() for member in members)


def with_release_samples(mask, release_samples):
    """Pad an already causal mask by a bounded release duration."""
    result = mask.copy()
    for index in np.flatnonzero(mask[:-1] & ~mask[1:]) + 1:
        result[index:index + release_samples] = True
    return result
