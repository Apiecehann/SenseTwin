"""PCM level correctness, informational levels and stereo independence."""
from __future__ import annotations

import math

CHANNEL_CORRELATION_LIMIT = 0.999


def peak_valid(wav):
    """Require finite, non-clipping stereo peaks without a loudness target."""
    peak = wav.get("peak_dbfs")
    return _finite(peak) and peak < 0.0 and channel_peaks_valid(
        wav.get("per_channel", []))


def channel_peaks_valid(channels):
    return len(channels) == 2 and all(
        _finite(item.get("peak_dbfs")) and item["peak_dbfs"] < 0.0
        for item in channels)


def channels_independent(wav):
    """Reject identical, inverted, scaled or near-duplicate stereo PCM."""
    digests = wav.get("sha256", [])
    if not _distinct_hashes(digests):
        return False
    correlation = wav.get("channel_correlation")
    return bool(_finite(correlation)
            and abs(correlation) < CHANNEL_CORRELATION_LIMIT)


def informational_levels(wav, metrics):
    """Report provisional engineering levels without acceptance thresholds."""
    return {"peak_dbfs": wav.get("peak_dbfs"),
            "per_channel_peak_dbfs": [item.get("peak_dbfs") for item in
                                      wav.get("per_channel", [])],
            "active_friction_rms_dbfs": metrics.get(
                "active_friction_rms_dbfs"),
            "active_friction_peak_dbfs": metrics.get(
                "active_friction_peak_dbfs")}


def _distinct_hashes(digests):
    return (isinstance(digests, list) and len(digests) == 2
            and all(isinstance(item, str) and item for item in digests)
            and digests[0] != digests[1])


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)
