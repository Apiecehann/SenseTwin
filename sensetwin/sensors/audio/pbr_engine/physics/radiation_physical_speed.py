"""Hard physical-speed validation before any radiation backend selection."""
from __future__ import annotations

import numpy as np

from ..core.constants import C_AIR

_SPEED_TOLERANCE = 1.0e-12


def validate_physical_speeds(tasks) -> dict:
    """Reject real supersonic source or microphone motion before dispatch."""
    stats = dict(zoh_source_tasks=0, zoh_receiver_tasks=0,
                 max_source_speed=0.0, max_receiver_speed=0.0)
    for task in tasks:
        _validate_receiver(task, stats)
        if task.geometry_kind == 2:
            _validate_source(task, stats)
    return stats


def _validate_receiver(task, stats):
    receiver = task.physical_receivers
    if receiver is None:
        return
    _finite(receiver, "receiver", task)
    speed, index, seconds, delta, zoh = _maximum_speed(
        receiver, task.sample_rate)
    stats["max_receiver_speed"] = max(stats["max_receiver_speed"], speed)
    stats["zoh_receiver_tasks"] += int(zoh and speed > 0.0)
    _require_subsonic(speed, "microphone", task, index, seconds, delta, zoh)


def _validate_source(task, stats):
    track = np.asarray(task.track, dtype=np.float64)
    _finite(track, "source pose", task)
    if track.ndim != 2 or track.shape[1] != 7 or not len(track):
        raise ValueError(f"{_name(task)}: invalid source pose rows")
    _validate_quaternions(track[:, 3:], task)
    _finite(task.points, "source points", task)
    speed, index, seconds, delta, zoh = _source_speed(
        track, task.points, task.sample_rate)
    stats["max_source_speed"] = max(stats["max_source_speed"], speed)
    stats["zoh_source_tasks"] += int(zoh and speed > 0.0)
    _require_subsonic(speed, "source", task, index, seconds, delta, zoh)


def _validate_quaternions(quaternions, task):
    norms = np.linalg.norm(quaternions, axis=1)
    if not np.all(np.abs(norms - 1.0) <= 1.0e-9):
        row = int(np.flatnonzero(np.abs(norms - 1.0) > 1.0e-9)[0])
        raise ValueError(f"{_name(task)}: source pose quaternion row {row} "
                         "must have unit norm")


def _source_speed(track, points, sample_rate):
    seconds, zoh = _step_seconds(track, sample_rate)
    if not len(seconds):
        return 0.0, 0, 0.0, np.zeros(3), False
    translation = np.linalg.norm(np.diff(track[:, :3], axis=0), axis=1)
    angle = _quaternion_angle(track[:-1, 3:], track[1:, 3:])
    radius = float(np.max(np.linalg.norm(points, axis=1)))
    speeds = (translation + angle * radius) / seconds
    index = int(np.argmax(speeds))
    return (float(speeds[index]), index, float(seconds[index]),
            track[index + 1, :3] - track[index, :3], bool(zoh[index]))


def _quaternion_angle(first, second):
    dot = np.sum(first * second, axis=1)
    sign = np.where(dot >= 0.0, 1.0, -1.0)
    vector = np.linalg.norm(first - sign[:, None] * second, axis=1)
    scalar = np.linalg.norm(first + sign[:, None] * second, axis=1)
    return 2.0 * np.arctan2(vector, scalar)


def _maximum_speed(track, sample_rate):
    seconds, zoh = _step_seconds(track, sample_rate)
    if not len(seconds):
        return 0.0, 0, 0.0, np.zeros(3), False
    steps = np.diff(track, axis=0)
    speeds = np.linalg.norm(steps, axis=1) / seconds
    index = int(np.argmax(speeds))
    return (float(speeds[index]), index, float(seconds[index]),
            steps[index], bool(zoh[index]))


def _step_seconds(track, sample_rate):
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("sample_rate must be finite and positive")
    if len(track) < 2:
        return np.empty(0), np.empty(0, dtype=bool)
    changed = np.flatnonzero(np.any(track[1:] != track[:-1], axis=1)) + 1
    holds = np.ones(len(track) - 1, dtype=np.float64)
    zoh = np.zeros(len(track) - 1, dtype=bool)
    bounds = np.concatenate(([0], changed, [len(track)]))
    for index, change in enumerate(changed):
        left = change - bounds[index]
        right = bounds[index + 2] - change
        if left > 1 and right > 1:
            holds[change - 1] = min(left, right)
            zoh[change - 1] = True
    return holds / sample_rate, zoh


def _finite(values, name, task):
    if not np.all(np.isfinite(values)):
        flat = np.asarray(values).reshape(-1)
        index = int(np.flatnonzero(~np.isfinite(flat))[0])
        raise ValueError(f"{_name(task)}: {name} non-finite at flat sample "
                         f"{index}")


def _require_subsonic(speed, name, task, index, seconds, delta, zoh):
    limit = C_AIR * (1.0 + _SPEED_TOLERANCE)
    if not np.isfinite(speed) or speed > limit:
        times = task.times
        first = times[index] if len(times) else float("nan")
        last = times[index + 1] if len(times) > index + 1 else first
        clock = "ZOH run duration" if zoh else "1/sample_rate"
        pose_delta = np.array2string(delta, precision=9, separator=",")
        raise ValueError(
            f"real supersonic {name} motion: {_name(task)} "
            f"samples=[{index},{index + 1}] time_s=[{first:.12g},"
            f"{last:.12g}] pose_delta={pose_delta} dt={seconds:.12g}s "
            f"({clock}) speed={speed:.9g}m/s limit={limit:.9g}m/s")


def _name(task):
    return task.name or "unknown source/component/microphone"
