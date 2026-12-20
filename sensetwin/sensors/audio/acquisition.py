"""Stream ordered, directionally weighted 48 kHz pressure into signed ADCs."""
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .microphone_models import MicrophoneModel


@dataclass(frozen=True)
class DigitalBlock:
    """Channel-major signed codes and corresponding full-scale samples."""

    codes: np.ndarray
    samples: np.ndarray


def _pressure(data, count):
    values = np.asarray(data)
    if values.ndim != 2 or len(values) != count:
        raise ValueError("expected one pressure row per microphone")
    if values.dtype.kind not in "iuf" or not values.size:
        raise ValueError("expected nonempty real pressure")
    return _finite_pressure(values)


def _finite_pressure(values):
    values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite pressure")
    return values


def _filter(taps, tail, row):
    # Fixed tap order makes even a half-code tie independent of block size.
    if len(taps) == 1:
        return row * taps[0], tail
    data = np.concatenate((tail, row))
    result = np.zeros_like(row)
    for start, tap in enumerate(reversed(taps)):
        result += data[start:start + row.size] * tap
    return result, data[-tail.size:].copy()


def _convert(volts, model):
    rail = 1 << (model.bits - 1)
    peak = float(model.full_scale_v)
    fraction = np.clip(volts, -peak, peak) / peak
    codes = np.clip(np.rint(fraction * rail), -rail, rail - 1)
    return codes.astype(np.int32), codes / rail


class _Channel:
    def __init__(self, model, seed):
        self.model = model
        self.tail = np.zeros(len(model.response_fir) - 1)
        self.rng = np.random.default_rng(seed)

    def process(self, pressure):
        model = self.model
        signal, self.tail = _filter(
            model.response_fir, self.tail, pressure,
        )
        if model.noise_rms_pa:
            noise = self.rng.standard_normal(signal.size)
            signal += noise * float(model.noise_rms_pa)
        volts = signal * float(model.sensitivity_v_pa) * model.gain
        if not np.isfinite(volts).all():
            raise ValueError("nonfinite microphone voltage")
        return _convert(volts, model)


class Acquisition:
    """Advance all microphones atomically for each consecutive interval."""

    def __init__(self, models: Iterable[MicrophoneModel], *, seed: int = 0):
        self._models = _ordered_models(models)
        if type(seed) is not int or seed < 0:
            raise ValueError("expected nonnegative integer seed")
        self._seed = seed
        self.reset()

    def reset(self):
        """Rewind filter history and channel noise to episode start."""
        seeds = np.random.SeedSequence(self._seed).spawn(len(self._models))
        self._channels = tuple(map(_Channel, self._models, seeds))

    def process(self, pressure_pa) -> DigitalBlock:
        """Consume unclipped Pa. A rejected block can be retried."""
        rows = _pressure(pressure_pa, len(self._channels))
        trial = deepcopy(self._channels)
        with np.errstate(over="raise", invalid="raise"):
            results = map(_Channel.process, trial, rows)
            codes, samples = zip(*results, strict=True)
            block = DigitalBlock(np.stack(codes), np.stack(samples))
        self._channels = trial
        return block


def _ordered_models(models):
    ordered = tuple(models)
    resolved = (isinstance(m, MicrophoneModel) for m in ordered)
    if not ordered or not all(resolved):
        raise ValueError("expected resolved microphones")
    return ordered
