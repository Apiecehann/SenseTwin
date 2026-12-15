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
    normal = float(getattr(row, "normal_load_n", 0.0) or 0.0)
    force = np.asarray(
        getattr(row, "tangential_force_world_n", (0, 0, 0)))
    power = float(getattr(row, "power_w", 0.0) or 0.0)
    speed = float(getattr(row, "slip_speed_m_s", 0.0) or 0.0)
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
    tracks["v"][section] = -speeds[0][0] if speeds else 0.0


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
    if not off and release_left == 0:
        return True, 0, True
    release_left = _start_release(release_left, release_samples)
    release_left -= 1
    return release_left > 0, release_left, True


def _start_release(release_left, release_samples):
    return release_left if release_left else release_samples


def pair_mode(evidence):
    """Only explicit no-slip evidence silences a finger/specimen pair."""
    members = {evidence.member_a, evidence.member_b}
    finger = any("finger" in member.lower() for member in members)
    specimen = any("specimen" in member.lower() for member in members)
    if finger and specimen:
        return "finger_specimen"
    return "free"


def with_release_samples(mask, release_samples):
    """Pad an already causal mask by a bounded release duration."""
    result = mask.copy()
    for index in np.flatnonzero(mask[:-1] & ~mask[1:]) + 1:
        result[index:index + release_samples] = True
    return result
