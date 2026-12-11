"""Measure the table's loaded and unloaded decay without changing its model.

This is the measurement scaffold for the stage-3 table-load decision. The
formal loaded/unloaded experiment remains pending by user decision; measured
statics is implemented and is not the blocker. The script reports what the
supplied captures contain and never decides whether the block belongs in the
table assembly.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

from scripts.measure_single_tap import _normalized_samples


def _capture(samples, sr):
    """One finite mono capture at a positive sample rate."""
    values = _normalized_samples(samples)
    _check_capture_shape(values)
    _check_capture_rate(sr)
    _check_finite(values)
    return np.asarray(values, dtype=float)


def _check_capture_shape(values):
    if values.ndim != 1 or not len(values):
        raise ValueError("table measurement needs mono samples")


def _check_capture_rate(sr):
    if sr <= 0:
        raise ValueError("table measurement needs a positive sample rate")


def _check_finite(values):
    if not np.all(np.isfinite(values)):
        raise ValueError("table measurement needs finite samples")


def _band_limits(band_hz, sr):
    """A valid positive band inside the captured Nyquist interval."""
    if len(band_hz) != 2:
        raise ValueError("band_hz must contain low and high frequencies")
    low, high = (float(value) for value in band_hz)
    if not (0.0 < low < high < sr / 2.0):
        raise ValueError("band_hz must satisfy 0 < low < high < Nyquist")
    return low, high


def _spectral_peak(segment, sr, band_hz):
    """The strongest exact-FFT-bin frequency inside the requested band."""
    if not len(segment):
        return None
    size = 1 << (len(segment) * 8 - 1).bit_length()
    energy = abs(np.fft.rfft(segment, size)) ** 2
    freq = np.fft.rfftfreq(size, 1.0 / sr)
    selected = np.flatnonzero((freq >= band_hz[0]) & (freq <= band_hz[1]))
    if not len(selected) or not float(np.max(energy[selected])):
        return None
    return float(freq[selected[int(np.argmax(energy[selected]))]])


def _peak(segment):
    """The largest absolute sample, or zero for an empty segment."""
    return float(np.max(np.abs(segment))) if len(segment) else 0.0


def _settling_time(segment, sr):
    """Last -30 dB crossing in the supplied post-onset capture."""
    peak = _peak(segment)
    if peak == 0.0:
        return None
    crossings = _crossings(segment, peak)
    if not len(crossings):
        return None
    return 1000.0 * (int(crossings[-1]) + 1) / sr


def _crossings(segment, peak):
    return np.flatnonzero(np.abs(segment) >= peak * 10.0 ** -1.5)


def _onset_index(onset_s, sr, count):
    if not math.isfinite(onset_s) or onset_s < 0.0:
        raise ValueError("onset_s must be finite and non-negative")
    onset = round(onset_s * sr)
    if onset >= count:
        raise ValueError("onset_s lies outside the capture")
    return onset


def _band_segment(values, sr, onset, band_hz):
    sos = butter(4, band_hz, btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, values)[onset:]


def measure_table_load(samples, sr, onset_s, band_hz):
    """Return band level, spectral peak and -30 dB settling time."""
    values = _capture(samples, sr)
    low, high = _band_limits(band_hz, sr)
    onset = _onset_index(onset_s, sr, len(values))
    segment = _band_segment(values, sr, onset, (low, high))
    peak = _peak(segment)
    rms = float(np.sqrt(np.mean(segment**2))) if len(segment) else 0.0
    return {
        "onset_s": float(onset_s),
        "band_hz": [low, high],
        "spectral_peak_hz": _spectral_peak(segment, sr, (low, high)),
        "peak": peak,
        "rms": rms,
        "t30_ms": _settling_time(segment, sr) if peak else None,
        "silent": peak == 0.0,
    }


def _delta(before, after, key, *, absolute=False):
    """A signed difference, or None when either capture is silent."""
    first, second = before[key], after[key]
    if first is None or second is None:
        return None
    return second - first if absolute else second / first


def compare_table_load(unloaded, loaded, sr, onset_s, band_hz):
    """Compare two captures without making the assembly decision."""
    empty = measure_table_load(unloaded, sr, onset_s, band_hz)
    burdened = measure_table_load(loaded, sr, onset_s, band_hz)
    return {
        "unloaded": empty,
        "loaded": burdened,
        "peak_ratio": _delta(empty, burdened, "peak"),
        "rms_ratio": _delta(empty, burdened, "rms"),
        "t30_delta_ms": _delta(empty, burdened, "t30_ms", absolute=True),
        "formal_decision": "pending_user_measurement_decision",
    }


def _read_capture(path):
    """Read one WAV capture and return its sample rate and samples."""
    sr, samples = wavfile.read(path)
    return sr, samples


def main(argv=None):
    """Print a JSON comparison for two supplied table captures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unloaded", type=Path)
    parser.add_argument("loaded", type=Path)
    parser.add_argument("--onset", type=float, required=True)
    parser.add_argument("--band", type=float, nargs=2, required=True,
                        metavar=("LOW", "HIGH"))
    args = parser.parse_args(argv)
    sr_empty, empty = _read_capture(args.unloaded)
    sr_loaded, loaded = _read_capture(args.loaded)
    if sr_empty != sr_loaded:
        raise ValueError("both captures must use the same sample rate")
    report = compare_table_load(
        empty, loaded, sr_empty, args.onset, args.band)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
