"""Deterministic listening metrics shared by the acoustic gate tests."""
import numpy as np
from scipy.signal import resample_poly

from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR


def spectral(signal):
    return np.fft.rfftfreq(len(signal), 1/SR), abs(np.fft.rfft(signal))**2


def centroid(signal):
    f, p = spectral(signal)
    return np.average(f, weights=p)


def high_fraction(signal, hz):
    f, p = spectral(signal)
    return p[f > hz].sum()/p.sum()


def active_rms_and_peak(y, sample_rate=SR):
    """Same 25 ms, 1.8e-4 RMS activity gate as the canary report."""
    width = int(.025*sample_rate)
    frames = y[:len(y)//width*width].reshape(-1, width).astype(float)
    mean_square = np.mean(frames**2, axis=1)
    active = mean_square[mean_square > (1.8e-4)**2]
    assert active.size
    return 10*np.log10(np.mean(active)), 20*np.log10(np.max(abs(y)))


def listen_metrics(audio):
    mono = resample_poly(audio.astype(float), 1, 2)
    freq = np.fft.rfftfreq(len(mono), 2/SR)
    power = abs(np.fft.rfft(mono))**2
    def fraction(lo, hi):
        return power[(freq >= lo) & (freq < hi)].sum()/power.sum()
    return (
        mono,
        np.average(freq, weights=power),
        fraction,
        active_rms_and_peak(mono, SR//2),
    )
