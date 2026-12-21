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


def _levels(peak, energy, count):
    rms = float(np.sqrt(energy / max(count, 1)))
    return {"peak": float(peak), "peak_dbfs": dbfs(peak),
            "rms": rms, "rms_dbfs": dbfs(rms)}


class WavMetrics:
    """Measure encoded frames across arbitrary writer boundaries."""

    def __init__(self, channels, rate):
        self.channels = channels
        self.rate = rate
        self.width = max(1, round(GATE_WINDOW_S * rate))
        self.pending = np.empty((0, channels))
        self.energy = np.zeros(channels)
        self.peaks = np.zeros(channels)
        self.frames = self.active = 0
        self.gated_energy = 0.0

    def add(self, pcm):
        values = pcm.astype(np.float64) / 32768.0
        self.frames += len(values)
        peaks = np.max(np.abs(values), axis=0, initial=0.0)
        self.peaks = np.maximum(self.peaks, peaks)
        squares = values * values
        self.energy += squares.sum(axis=0)
        if self.pending.size:
            squares = np.concatenate((self.pending, squares))
        stop = len(squares) // self.width * self.width
        self.pending = squares[stop:].copy()
        blocks = squares[:stop].reshape(-1, self.width, self.channels)
        rms = np.sqrt(blocks.mean(axis=(1, 2)))
        gated = rms[rms > 10.0 ** (GATE_DBFS / 20.0)]
        self.active += gated.size
        self.gated_energy += float(np.sum(gated * gated))

    def _gate(self):
        rms = float(np.sqrt(self.gated_energy / max(1, self.active)))
        frames = self.active * self.width
        return {"window_s": GATE_WINDOW_S, "gate_dbfs": GATE_DBFS,
                "rms": rms, "rms_dbfs": dbfs(rms),
                "duration_s": frames / self.rate,
                "fraction": frames / max(1, self.frames),
                "window_count": self.active}

    def report(self):
        rows = [{"channel": i,
                 **_levels(self.peaks[i], self.energy[i], self.frames)}
                for i in range(self.channels)]
        full = _levels(self.peaks.max(), self.energy.sum(),
                       self.frames * self.channels)
        return {"sample_rate": self.rate, "channels": self.channels,
                "sample_count": self.frames,
                "duration_s": self.frames / self.rate,
                "peak": full["peak"], "peak_dbfs": full["peak_dbfs"],
                "full_rms": full["rms"], "full_rms_dbfs": full["rms_dbfs"],
                "channel_metrics": rows, "gated": self._gate()}


def wav_metrics(path):
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        metrics = WavMetrics(channels, source.getframerate())
        while block := source.readframes(16384):
            pcm = np.frombuffer(block, dtype="<i2")
            metrics.add(pcm.reshape(-1, channels))
    return metrics.report()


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
        "parameter_work_j": metrics.get("parameter_work_j"),
        "contact_storage_j": metrics.get("contact_storage_j"),
        "contact_loss_j": metrics.get("contact_loss_j"),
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
