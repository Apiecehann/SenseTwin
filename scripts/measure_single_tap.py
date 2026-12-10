"""Measure one strike using canonical onset, peak and physical windows.

``drop20_db`` is ``env[-10 ms] - env[20 ms]`` about the peak. It is None
when either sample is silent. ``drop20_from_peak_db`` preserves the former
``env[0 ms] - env[20 ms]`` behavior for existing analysis callers.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

_BOUNDS = (0, 250, 500, 900, 1800, 4000, 6000, 12000)
_WINDOWS = (("attack", 0, 8), ("body", 8, 40), ("tail", 40, 120))


def _normalized_samples(samples):
    """Scale PCM to full scale, leaving floating-point amplitudes alone."""
    values = np.asarray(samples)
    if values.dtype.kind == "f":
        return np.asarray(values, dtype=float)
    if values.dtype == np.uint8:
        return (values.astype(float) - 128.0) / 128.0
    return _signed_pcm(values)


def _signed_pcm(values):
    if values.dtype.kind != "i":
        raise ValueError("measure needs float or PCM samples")
    # scipy left-justifies PCM24 in int32, just like other signed PCM.
    scale = float(1 << (values.dtype.itemsize * 8 - 1))
    return values.astype(float) / scale


def db(amplitude):
    return (float(20*np.log10(amplitude))
            if amplitude > 0 else None)


def window_bands(segment, sr, *, taper=False):
    """Rectangular/Hann window power bands with exact-Hz zero padding."""
    signal = window_signal(segment, taper)
    if signal is None:
        return empty_window()
    size = 1 << (len(signal)*8-1).bit_length()
    energy = abs(np.fft.rfft(signal, size))**2
    energy[1:-1] *= 2
    freq = np.fft.rfftfreq(size, 1/sr)
    total = energy.sum()

    return dict(
        rms_dbfs=db(np.sqrt(np.mean(segment**2))),
        bands_pct=band_percentages(energy, freq, total, sr),
        weight_pct=band_percent(energy, freq, total, 150, 900),
        mid_pct=band_percent(energy, freq, total, 500, 900),
        edge_pct=band_percent(energy, freq, total, 1800, 6000),
        max_240hz_pct=dominance_percent(energy, freq, total),
        spectral_peak_hz=float(freq[energy.argmax()]) if total else None,
    )


def window_signal(segment, taper):
    segment = np.asarray(segment, dtype=float)
    if not len(segment):
        return None
    return segment*np.hanning(len(segment)) if taper else segment


def band_percentages(energy, freq, total, sr):
    bounds = _BOUNDS+(sr/2+1,)
    return [band_percent(energy, freq, total, a, b)
            for a, b in zip(bounds, bounds[1:])]


def band_percent(energy, freq, total, low, high):
    selected = energy[(freq >= low) & (freq < high)].sum()
    return float(100*selected/total) if total else None


def dominance_percent(energy, freq, total):
    if not total:
        return None
    cumulative = np.r_[0., np.cumsum(energy)]
    span = np.searchsorted(freq, freq+240, side="right")
    return float(100*np.max(cumulative[span]-cumulative[:-1])/total)


def empty_window():
    """The metric schema for a silent or unavailable window."""
    return dict(rms_dbfs=None, bands_pct=[None]*8, weight_pct=None,
                mid_pct=None, edge_pct=None, max_240hz_pct=None,
                spectral_peak_hz=None)


def envelope_dbfs(y, sr, peak):
    """One-millisecond absolute maxima at 10 ms steps about the peak."""
    width = max(1, round(.001*sr))

    def level(t):
        start = peak+round(t*sr/1000)
        sample = y[max(0, start):max(0, start)+width]
        return db(np.max(abs(sample))) if len(sample) else None

    return {t: level(t) for t in range(-10, 81, 10)}


def settling_time(y, sr, peak):
    """Last -30 dB crossing in the isolated 120 ms peak window."""
    top = abs(y[peak])
    tail = abs(y[peak:peak+round(.12*sr)])
    if not len(tail) or top <= 0:
        return None
    crossings = np.flatnonzero(tail >= top*10**(-1.5))
    if not len(crossings):
        return 0.
    return 1000*(crossings[-1]+1)/sr


def measure(y, sr, onset):
    """Return attack/body/tail metrics for one canonical onset in seconds."""
    y = _normalized_samples(y)
    if y.ndim != 1 or not len(y) or sr <= 0 or onset < 0:
        raise ValueError("measure needs mono samples, positive sr and onset")
    start = int(onset*sr)
    if start >= len(y):
        raise ValueError("onset lies outside the captured signal")
    search = y[start:start+max(1, round(.008*sr))]
    peak = start+int(np.argmax(abs(search)))
    env = envelope_dbfs(y, sr, peak)
    windows = {name: window_bands(slice_samples(y, start, sr, a, b), sr)
               for name, a, b in _WINDOWS}
    tapered = {
        name: window_bands(slice_samples(y, peak, sr, a, b), sr, taper=True)
        for name, a, b in _WINDOWS
    }
    return dict(
        onset_s=onset, peak_relative_hann=tapered,
        bands_hz=list(_BOUNDS)+[sr/2],
        peak_delay_ms=float(1000*(peak-start)/sr), peak_dbfs=db(abs(y[peak])),
        env_dbfs=env,
        drop20_db=difference(env[-10], env[20]),
        drop20_from_peak_db=difference(env[0], env[20]),
        t30_ms=settling_time(y, sr, peak), **windows,
    )


def slice_samples(y, origin, sr, low_ms, high_ms):
    start = origin+round(low_ms*sr/1000)
    stop = origin+round(high_ms*sr/1000)
    return y[max(0, start):max(0, stop)]


def difference(first, second):
    return first-second if first is not None and second is not None else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    args = parser.parse_args()
    sr, y = wavfile.read(args.wav)
    metadata = json.loads(args.wav.with_suffix(".json").read_bytes())
    print(json.dumps([measure(y, sr, t)
                      for t in metadata["event_times_s"]], indent=2))
