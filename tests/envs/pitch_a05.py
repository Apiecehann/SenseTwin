"""Measure stationary A05 free decay in a mono receiver WAV."""

import argparse

import numpy as np
from scipy.io import wavfile
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks


def _window(signal, rate, release_s):
    start = round((release_s + 0.03) * rate)
    end = round((release_s + 0.23) * rate)
    if not (0 <= release_s and end <= len(signal)):
        raise ValueError("expected 230 ms of decay after release")
    if signal.ndim != 1 or rate < 2000:
        raise ValueError("expected mono audio at 2 kHz or higher")
    return signal[start:end] * np.hanning(end - start)


def fundamental(signal, rate, release_s):
    """Refine a one-Hz FFT peak with a continuous Fourier transform."""
    data = _window(signal, rate, release_s)
    spectrum = np.abs(np.fft.rfft(data, rate))
    peak = 370 + np.argmax(spectrum[370:481])
    if not spectrum[peak] > 0.01 * spectrum.max():
        raise ValueError("no clear A05 fundamental")
    peaks, _ = find_peaks(spectrum, height=.9 * spectrum[peak])
    nearby = peaks[(370 <= peaks) & (peaks <= 480)]
    if len(nearby) != 1:
        raise ValueError("ambiguous A05 fundamental")
    phase = -2j * np.pi * np.arange(len(data)) / rate

    def objective(hz):
        return -abs(data @ np.exp(phase * hz))

    bounds = (peak - 1, peak + 1)
    return minimize_scalar(objective, bounds=bounds, method="bounded").x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("release_s", nargs="+", type=float)
    args = parser.parse_args()
    rate, signal = wavfile.read(args.wav)
    print("release_s,hz,cents_from_440")
    for release in args.release_s:
        hz = fundamental(signal, rate, release)
        cents = 1200 * np.log2(hz / 440)
        print(f"{release:.6f},{hz:.4f},{cents:.3f}")


if __name__ == "__main__":
    main()
