"""Immutable receiver settings shared by observation and acquisition."""
from dataclasses import dataclass
from math import isfinite
from numbers import Real


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("expected a microphone setting in real units")
    if not isfinite(value):
        raise ValueError("nonfinite microphone setting")
    return float(value)


def _response(values):
    if not isinstance(values, (tuple, list)):
        raise ValueError("expected causal FIR taps")
    taps = tuple(map(_finite, values))
    if not any(taps):
        raise ValueError("missing or silent microphone response")
    return taps


def _check_identity(model, polar_pressure):
    if not isinstance(model, str) or not model.strip():
        raise ValueError("missing microphone model")
    if not 0 <= _finite(polar_pressure) <= 1:
        raise ValueError("invalid first-order pressure fraction")


def _gain(db):
    try:
        gain = 10.0 ** (db / 20)
    except OverflowError as exc:
        raise ValueError("preamp overflow") from exc
    if not gain:
        raise ValueError("preamp underflow")
    return gain


@dataclass(frozen=True)
class MicrophoneModel:
    """Resolved settings, with peak voltage and input-equivalent RMS noise."""

    model: str
    polar_pressure: float
    response_fir: tuple[float, ...]
    sensitivity_v_pa: float
    noise_rms_pa: float
    gain_db: float
    full_scale_v: float
    bits: int

    def __post_init__(self):
        _check_identity(self.model, self.polar_pressure)
        if type(self.bits) is not int or not 2 <= self.bits <= 32:
            raise ValueError("ADC requires 2 to 32 signed bits")
        object.__setattr__(self, "response_fir", _response(self.response_fir))
        self._check_levels()

    def _check_levels(self):
        if _finite(self.noise_rms_pa) < 0:
            raise ValueError("negative noise level")
        levels = self.sensitivity_v_pa, self.full_scale_v
        if min(map(_finite, levels)) <= 0:
            raise ValueError("expected positive sensitivity and full scale")
        _gain(_finite(self.gain_db))

    @property
    def gain(self):
        return _gain(float(self.gain_db))


REFERENCE = MicrophoneModel(
    model="empirical_reference",
    polar_pressure=1.0,
    response_fir=(1.0,),
    sensitivity_v_pa=0.01,
    noise_rms_pa=0.0004,
    gain_db=20.0,
    full_scale_v=1.0,
    bits=24,
)
