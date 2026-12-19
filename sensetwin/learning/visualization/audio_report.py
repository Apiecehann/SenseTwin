"""Encoded-WAV and modal-energy diagnostics for offline PBR audio."""
from __future__ import annotations

import wave

import numpy as np

from ...sensors.audio.pbr_engine.render.modal_energy import _ENERGY_EPS
from .replay_observation import SAMPLE_RATE

GATE_WINDOW_S = 0.025
GATE_DBFS = -60.0


def dbfs(value):
    return float(20.0 * np.log10(value)) if value > 0.0 else None


def _channel_metrics(values):
    peak = float(np.max(np.abs(values), initial=0.0))
    rms = float(np.sqrt(np.mean(values * values))) if values.size else 0.0
    return {"peak": peak, "peak_dbfs": dbfs(peak),
            "rms": rms, "rms_dbfs": dbfs(rms)}


def _gated_metrics(values, sample_rate):
    width = int(round(GATE_WINDOW_S * sample_rate))
    count = values.shape[0] // width
    if not count:
        return {"window_s": GATE_WINDOW_S, "gate_dbfs": GATE_DBFS,
                "rms": 0.0, "rms_dbfs": None, "duration_s": 0.0,
                "fraction": 0.0, "window_count": 0}
    blocks = values[:count * width].reshape(count, width, values.shape[1])
    rms = np.sqrt(np.mean(blocks * blocks, axis=(1, 2)))
    gate = 10.0 ** (GATE_DBFS / 20.0)
    gated = rms[rms > gate]
    total = float(np.sqrt(np.mean(gated * gated))) if gated.size else 0.0
    duration = float(gated.size * width / sample_rate)
    length = values.shape[0] / sample_rate
    return {"window_s": GATE_WINDOW_S, "gate_dbfs": GATE_DBFS,
            "rms": total, "rms_dbfs": dbfs(total),
            "duration_s": duration, "fraction": duration / length,
            "window_count": int(gated.size)}


def wav_metrics(path):
    with wave.open(str(path), "rb") as source:
        rate, channels, count = (source.getframerate(), source.getnchannels(),
                                 source.getnframes())
        pcm = np.frombuffer(source.readframes(count), dtype="<i2")
    values = pcm.astype(np.float64).reshape(-1, channels) / 32768.0
    rows = [{"channel": index, **_channel_metrics(values[:, index])}
            for index in range(channels)]
    full = _channel_metrics(values.reshape(-1))
    return {"sample_rate": rate, "channels": channels,
            "sample_count": int(values.shape[0]),
            "duration_s": values.shape[0] / rate,
            "peak": full["peak"], "peak_dbfs": full["peak_dbfs"],
            "full_rms": full["rms"], "full_rms_dbfs": full["rms_dbfs"],
            "channel_metrics": rows, "gated": _gated_metrics(values, rate)}


def event_metrics(events, duration):
    times = [float(event.time_s) for event in events
             if np.isfinite(event.time_s) and 0.0 <= event.time_s < duration]
    energy = sum(float(event.energy_j) for event in events
                 if np.isfinite(event.energy_j) and event.energy_j > 0.0)
    return {"count": len(events), "in_clip_count": len(times),
            "times_s": times,
            "first_time_s": min(times) if times else None,
            "last_time_s": max(times) if times else None,
            "total_energy_j": float(energy)}


def _source_work(source):
    power = np.asarray(source.power_w, dtype=np.float64)
    times = np.asarray(source.sample_times_s, dtype=np.float64)
    if power.size == 1:
        return float(power[0] * (source.end_s - source.start_s))
    return float(np.trapezoid(power, times)) if power.size > 1 else 0.0


def captured_friction_work(sources):
    return float(sum(_source_work(source) for source in sources))


def friction_allowance(sources, n_samples):
    from ...sensors.audio.pbr_engine.core.friction_tracks import (
        resample_friction_source_active,
    )
    work = 0.0
    for source in sources:
        active, _start = resample_friction_source_active(source, n_samples)
        if active is not None:
            work += float(np.sum(active.power_w)) / SAMPLE_RATE
    return float(work)


def _totals(rows):
    keys = ("input_work_j", "radiated_energy_j", "nonradiative_loss_j",
            "vibration_energy_j")
    return {key: float(sum(row[key] for row in rows)) for key in keys}


def _balance_tolerance(rows, totals):
    samples = max(1, sum(int(row.get("audited_samples", 0)) for row in rows))
    scale = max(abs(value) for value in totals.values())
    return 64.0 * _ENERGY_EPS * samples * scale


def _utilization_reason(friction, allowance):
    if friction is None:
        return "friction_work_unavailable"
    return _allowance_reason(allowance)


def _allowance_reason(allowance):
    if allowance is None:
        return "friction_allowance_unavailable"
    return "zero_friction_allowance" if allowance <= 0.0 else None


def _utilization(friction, allowance, rows):
    reason = _utilization_reason(friction, allowance)
    ratio = None if reason else friction / allowance
    return {"available": ratio is not None, "ratio": ratio,
            "reason": reason,
            "renderer_max_work_ratio": max(
                (row.get("max_work_ratio", 1.0) for row in rows), default=1.0)}


def energy_audit(observation, metadata):
    if metadata.get("measured_points"):
        return _point_audit(metadata)
    rows = tuple(metadata.get("modal_energy", {}).values())
    totals = _totals(rows)
    allowance = _applied_or_fallback(
        metadata, "allowance_work_j",
        lambda: friction_allowance(
            observation.friction_sources, observation.n_samples))
    captured = _applied_or_fallback(
        metadata, "captured_work_j",
        lambda: captured_friction_work(observation.friction_sources))
    friction = metadata.get("friction_input_work_j")
    residual = totals["input_work_j"] - totals["radiated_energy_j"]
    residual -= totals["nonradiative_loss_j"] + totals["vibration_energy_j"]
    return {
        "captured_friction_work_j": captured,
        "friction_work_allowance_j": allowance,
        "modal_input_work_j": totals["input_work_j"],
        "friction_input_work_j": friction,
        "impact_input_work_j": metadata.get("impact_input_work_j"),
        "radiated_energy_j": totals["radiated_energy_j"],
        "nonradiative_loss_j": totals["nonradiative_loss_j"],
        "vibration_energy_j": totals["vibration_energy_j"],
        "balance_residual_j": float(residual),
        "balance_tolerance_j": float(_balance_tolerance(rows, totals)),
        "allowance_utilization": _utilization(friction, allowance, rows),
    }


def _point_audit(metrics):
    friction = metrics.get("friction_input_work_j")
    allowance = metrics.get("allowance_work_j")
    utilization = _utilization(friction, allowance, ())
    utilization["renderer_max_work_ratio"] = None
    return {
        "captured_friction_work_j": metrics.get("captured_work_j"),
        "friction_work_allowance_j": allowance,
        "modal_input_work_j": metrics.get("input_work_j"),
        "normal_input_work_j": metrics.get("normal_input_work_j"),
        "friction_input_work_j": friction,
        "impact_input_work_j": None,
        "radiated_energy_j": metrics.get("radiated_energy_j"),
        "nonradiative_loss_j": metrics.get("loss_energy_j"),
        "vibration_energy_j": metrics.get("unradiated_energy_j"),
        "balance_residual_j": metrics.get("energy_balance_residual_j"),
        "balance_tolerance_j": metrics.get("balance_tolerance_j"),
        "allowance_utilization": utilization,
    }


def _applied_or_fallback(metadata, name, fallback):
    value = metadata.get(name)
    return float(value) if value is not None else fallback()
