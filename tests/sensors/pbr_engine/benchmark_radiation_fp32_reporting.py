"""Concise magnitude-aware summaries for the FP32 radiation benchmark."""
from __future__ import annotations

import math


_TIME_UNITS = (
    (1.0e-6, 1.0e6, "ns"),
    (1.0e-3, 1.0e3, "µs"),
    (1.0, 1.0, "ms"),
    (math.inf, 1.0e-3, "s"),
)
_STAGES = (
    ("Moving geometry", "geometry"),
    ("Gain/readout", "gain_readout"),
    ("Full chain", "full_chain"),
)


def _time_unit(seconds):
    for limit, scale, unit in _TIME_UNITS:
        if seconds < limit:
            return scale, unit
    raise AssertionError("unreachable time unit")


def _noise_decimals(noise):
    if noise <= 0.0:
        return 3
    return max(0, min(3, -math.floor(math.log10(noise))))


def _stats_text(stats, scale, decimals):
    median = stats["median"] * scale
    iqr = stats["iqr"] * scale
    minimum = stats["minimum"] * scale
    maximum = stats["maximum"] * scale
    return (f"{median:.{decimals}f} [{iqr:.{decimals}f}] "
            f"{minimum:.{decimals}f}–{maximum:.{decimals}f}")


def _speedup_text(stage):
    speedup = stage["speedup"]
    orders = stage["fp64"].get("speedup_orders", [])
    if len(orders) < 2:
        return f"speedup {speedup:.2f}x (point estimate/noisy)"
    low, high = min(orders), max(orders)
    decimals = max(2, _noise_decimals(high - low))
    return (f"speedup {speedup:.{decimals}f}x "
            f"(observed {low:.{decimals}f}–{high:.{decimals}f}x "
            "across orders)")


def _stage_text(label, stage):
    seconds = max(stage[dtype]["gpu_ms"]["median"]
                  for dtype in ("fp64", "fp32")) / 1000.0
    scale, unit = _time_unit(seconds)
    lines = [f"{label} ({unit}; median [IQR], min–max):"]
    for dtype in ("fp64", "fp32"):
        gpu_ms = stage[dtype]["gpu_ms"]
        decimals = _noise_decimals(gpu_ms["iqr"] * scale)
        stats = _stats_text(gpu_ms, scale, decimals)
        lines.append(f"  {dtype.upper()}: {stats} {unit}")
    lines.append(f"  {_speedup_text(stage)}")
    return lines


def format_timing_summary(report):
    lines = ["FP32 radiation benchmark — CUDA event timing:"]
    for label, key in _STAGES:
        lines.extend(_stage_text(label, report[key]))
    return "\n".join(lines)
