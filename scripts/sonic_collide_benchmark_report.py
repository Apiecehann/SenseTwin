"""Acceptance policy and resource summaries for Sonic Collide reports."""
from __future__ import annotations

import math

import numpy as np

PEAK_DBFS_RANGE = (-36.0, -1.0)
GATED_RMS_DBFS_RANGE = (-50.0, -18.0)


def summary(samples, key, scale=1.0):
    values = [sample[key] * scale for sample in samples
              if sample.get(key) is not None]
    if not values:
        return None
    return {"mean": sum(values) / len(values), "max": max(values),
            "samples": len(values)}


def sampling_summary(samples, interval):
    times = [sample["elapsed_s"] for sample in samples]
    return {"requested_interval_s": interval, "sample_count": len(samples),
            "observed_interval_s": (
                float(np.mean(np.diff(times))) if len(times) > 1 else None),
            "duration_s": times[-1] - times[0] if times else 0.0}


def resource_summary(samples, interval, logical, peak_rss, gpu_probe):
    return {
        "sampling": sampling_summary(samples, interval),
        "cpu_percent": summary(samples, "cpu_percent"),
        "cpu_process_percent": summary(samples, "cpu_percent"),
        "cpu_capacity_percent": summary(samples, "cpu_percent", 1.0 / logical),
        "peak_rss_bytes": peak_rss,
        "sampled_peak_rss_bytes": summary(samples, "memory_rss_bytes"),
        "gpu_available": bool(gpu_probe and gpu_probe.get("gpu_available"))
        or any(sample.get("gpu_available") for sample in samples),
        "gpu_device": gpu_probe.get("name") if gpu_probe else None,
        "gpu_memory_total_mib": (
            gpu_probe.get("memory_total_mib") if gpu_probe else None),
        "gpu_utilization_percent": summary(samples, "utilization_percent"),
        "gpu_memory_used_mib": summary(samples, "memory_used_mib"),
    }


def _in_range(value, limits):
    return value is not None and limits[0] <= value <= limits[1]


def _funded(energy):
    allowance = energy.get("friction_work_allowance_j", 0.0)
    if allowance <= 0.0:
        return True
    utilization = energy.get("allowance_utilization", {})
    return bool(utilization.get("available")) and (
        utilization["ratio"] <= 1.0 + 1e-12)


def acceptance(result):
    wav = result.get("wav", {})
    events = result.get("events_summary", {})
    energy = result.get("energy_audit", {})
    checks = {
        "peak_dbfs": _in_range(wav.get("peak_dbfs"), PEAK_DBFS_RANGE),
        "gated_rms_dbfs": _in_range(
            wav.get("gated", {}).get("rms_dbfs"), GATED_RMS_DBFS_RANGE),
        "events_present": events.get("in_clip_count", 0) > 0,
        "event_timing_valid": all(
            events.get(key) is not None and math.isfinite(events[key])
            for key in ("first_time_s", "last_time_s")),
        "event_energy_positive": events.get("total_energy_j", 0.0) > 0.0,
        "energy_finite": bool(energy) and all(
            math.isfinite(value) for key, value in energy.items()
            if key.endswith("_j") and value is not None),
        "energy_balanced": abs(
            energy.get("balance_residual_j", math.inf)) <= (
                energy.get("balance_tolerance_j", -1.0)),
        "modal_input_positive": energy.get("modal_input_work_j", 0.0) > 0.0,
        "friction_allowance_funded": _funded(energy),
    }
    return {"passed": all(checks.values()), "checks": checks,
            "peak_dbfs_range": list(PEAK_DBFS_RANGE),
            "gated_rms_dbfs_range": list(GATED_RMS_DBFS_RANGE),
            "policy": "engineering_scene_acceptance_not_calibration"}
