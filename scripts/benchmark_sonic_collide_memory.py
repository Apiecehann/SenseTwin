"""Stage-explicit bounded-memory checks for Sonic Collide benchmarks."""
from __future__ import annotations

import math

MIB = 1024 * 1024
ALLOCATOR_NOISE_BYTES = 64 * MIB


def bounded_result(short, long, processing_bytes, cache_bytes,
                   cache_limit=64 * MIB):
    """Compare same-stage apply peaks/working sets and fixed-cache limits."""
    short_peak = short.get("peak_rss_bytes")
    long_peak = long.get("peak_rss_bytes")
    warm = short.get("warmup_complete") is True and long.get(
        "warmup_complete") is True
    values = list(processing_bytes or ())
    checks = {"warmup_complete": warm,
              "peak_rss_ok": _peak_rss_ok(short_peak, long_peak),
              "processing_ok": _bounded_processing_bytes(values),
              "working_set_ok": _working_sets_ok(
                  values, short_peak, long_peak),
              "cache_ok": _cache_limit_ok(cache_bytes, cache_limit)}
    return {"passed": all(checks.values()), **checks,
            "comparison_stage": "apply",
            "apply_peak_rss_bytes": {"short": short_peak, "long": long_peak},
            "apply_working_set_bytes": {
                "short": values[1] if len(values) == 2 else None,
                "long": values[0] if len(values) == 2 else None},
            "short_peak_rss_bytes": short_peak,
            "long_peak_rss_bytes": long_peak, "processing_bytes": values,
            "cache_bytes": cache_bytes, "cache_limit_bytes": cache_limit,
            "allocator_noise_bytes": ALLOCATOR_NOISE_BYTES}


def _nonnegative(value):
    return (isinstance(value, (int, float)) and math.isfinite(value)
            and value >= 0.0)


def _peak_rss_ok(short_peak, long_peak):
    return (_nonnegative(short_peak) and _nonnegative(long_peak)
            and long_peak <= short_peak + ALLOCATOR_NOISE_BYTES)


def _bounded_processing_bytes(values):
    return (len(values) == 2 and all(_nonnegative(value) for value in values)
            and max(values) - min(values) <= ALLOCATOR_NOISE_BYTES)


def _working_sets_ok(values, short_peak, long_peak):
    if not _bounded_processing_bytes(values):
        return False
    return (_working_set_ok(values[0], long_peak)
            and _working_set_ok(values[1], short_peak))


def _working_set_ok(value, peak):
    return (_nonnegative(value) and _nonnegative(peak)
            and value <= peak + ALLOCATOR_NOISE_BYTES)


def _cache_limit_ok(cache_bytes, cache_limit):
    return (_nonnegative(cache_bytes) and _nonnegative(cache_limit)
            and cache_bytes <= cache_limit)
