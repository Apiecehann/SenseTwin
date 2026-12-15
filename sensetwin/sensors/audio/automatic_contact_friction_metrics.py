"""Scalar automatic-friction activity metrics for streaming manifests."""
from __future__ import annotations

from .pbr_engine.render.statistical_friction_activity import (
    N_ON, P_ON, RELEASE_S, V_ON,
)


def activity_metrics(rows, sr=48000):
    """Return fixed activity/work scalars using the renderer gate policy."""
    state = {"active": False, "release_left": 0.0}
    result = {"active_samples": 0, "captured_work_j": 0.0,
              "allowance_work_j": 0.0}
    ordered = sorted(rows, key=lambda item: (
        getattr(item, "start_s", 0.0), getattr(item, "end_s", 0.0)))
    for row in ordered:
        _metrics_row(row, sr, state, result)
    result["active_samples"] = int(round(result["active_samples"]))
    return result


def _metrics_row(row, sr, state, result):
    duration = _duration(row)
    active = _metrics_gate(row, state)
    active_s = _metrics_active_s(state, active, duration)
    power = max(0.0, float(getattr(row, "power_w", 0.0) or 0.0))
    result["active_samples"] += active_s * sr
    result["captured_work_j"] += power * active_s
    result["allowance_work_j"] += power * duration


def _duration(row):
    start = float(getattr(row, "start_s", 0.0))
    end = float(getattr(row, "end_s", start))
    return max(0.0, end - start)


def _metrics_gate(row, state):
    was_active = state["active"]
    load = float(getattr(row, "normal_load_n", 0.0) or 0.0)
    speed = float(getattr(row, "slip_speed_m_s", 0.0) or 0.0)
    power = float(getattr(row, "power_w", 0.0) or 0.0)
    on = all((load >= N_ON, speed >= V_ON, power >= P_ON))
    off = any((load < 0.5 * N_ON, speed < 0.5 * V_ON,
               power < 0.5 * P_ON))
    state["active"] = on or was_active
    if on:
        state["release_left"] = 0.0
    elif was_active and off and state["release_left"] <= 0.0:
        state["release_left"] = RELEASE_S
    return state["active"]


def _metrics_active_s(state, active, duration):
    if active and state["release_left"] <= 0.0:
        return duration
    if not active or state["release_left"] <= 0.0:
        return 0.0
    return _release_duration(state, duration)


def _release_duration(state, duration):
    held = min(duration, state["release_left"])
    state["release_left"] -= held
    if state["release_left"] <= 0.0:
        state["active"] = False
    return held
