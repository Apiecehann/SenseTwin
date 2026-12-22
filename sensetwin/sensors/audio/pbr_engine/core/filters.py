"""Marshal one-dimensional DSP buffers for native FP64 operations."""

import numpy as np

from .numeric import numeric


def _initial(state, shape):
    initial = np.zeros(shape) if state is None else np.asarray(state)
    if initial.shape != shape:
        raise ValueError("Invalid filter state shape")
    return initial


def _run(op, params, x, state, shape):
    initial = _initial(state, shape)
    packed = np.concatenate((params, initial.ravel()))
    data = numeric(op, packed, x, len(x) + initial.size)
    if state is None:
        return data[:len(x)]
    return data[:len(x)], data[len(x):].reshape(shape)


def _causal(b, x):
    return numeric(660, b, x, len(x)) if len(x) else np.empty(0)


def _coefficients(b, a, dtype):
    width = max(len(a), len(b))
    params = np.zeros(2 * width, dtype=dtype)
    params[:len(b)] = b
    params[width:width + len(a)] = a
    return params, width


def _complex_filter(b, a, x, zi):
    params, width = _coefficients(b, a, np.complex128)
    initial = _initial(zi, (width - 1,))
    packed = np.concatenate((params, initial)).view(np.float64)
    drive = np.ascontiguousarray(x, dtype=np.complex128).view(np.float64)
    size = drive.size + 2 * initial.size
    values = numeric(669, packed, drive, size).view(np.complex128)
    if zi is None:
        return values[:len(x)]
    return values[:len(x)], values[len(x):]


def lfilter(b, a, x, *, zi=None):
    """Filter a real or complex drive, preserving complex poles and state."""
    x = np.asarray(x)
    if any(map(np.iscomplexobj, (b, a, x, zi))):
        return _complex_filter(b, a, x, zi)
    if len(a) == 1:
        return _causal(b, x)
    params, width = _coefficients(b, a, np.float64)
    return _run(650, params, x, zi, (width - 1,))


def sosfilt(sos, x, *, zi=None):
    """Filter a stream through a cascade of second-order sections."""
    return _run(651, np.ravel(sos), x, zi, (len(sos), 2))


def _sections(order, band):
    return order if band else (order + 1) // 2


def butter(order, cutoff, btype="low", *, fs, output):
    """Return the engine's Butterworth sections in normalized SOS form."""
    if output != "sos":
        raise ValueError("Expected second-order sections")
    high = btype in ("high", "highpass")
    band = btype == "bandpass"
    lo, hi = cutoff if band else (cutoff, 0.)
    count = _sections(order, band)
    params = (order, fs, lo, hi, high)
    return numeric(654, params, (), 6 * count).reshape(count, 6)


def iirpeak(center, quality, *, fs):
    return numeric(655, (center, quality, fs), (), 6).reshape(2, 3)


def fftconvolve(x, kernel, mode="full"):
    if not len(x) or not len(kernel):
        return np.empty(0)
    full = numeric(656, kernel, x, len(x) + len(kernel) - 1)
    if mode == "same":
        start = (len(kernel) - 1) // 2
        return full[start:start + len(x)]
    return full


def firwin(taps, cutoff, *, fs):
    return numeric(657, (cutoff, fs), (), taps)


def filter_variance(band):
    return float(numeric(658, (), band, 1)[0])


def filter_duration(sos, sr, lo):
    return tuple(map(int, numeric(659, (sr, lo), sos, 2)))
