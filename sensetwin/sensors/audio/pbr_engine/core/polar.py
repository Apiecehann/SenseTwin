"""Pressure filters for local directions toward incoming waves."""
from dataclasses import dataclass

import numpy as np

from .microphone import MicrophoneError


@dataclass(frozen=True)
class FirstOrder:
    """Omni at one, cardioid at half and figure-eight at zero."""

    pressure: float = 1.

    def __post_init__(self):
        if not 0 <= self.pressure <= 1:
            raise MicrophoneError("invalid pressure fraction")

    def taps(self, directions):
        return self.pressure + (1 - self.pressure) * directions[:, :1]


def _rows(values):
    data = np.array(values, dtype=float)
    if data.ndim != 2 or not data.size:
        raise MicrophoneError("expected nonempty calibration matrix")
    if not np.isfinite(data).all():
        raise MicrophoneError("nonfinite calibration")
    data.flags.writeable = False
    return data


class Measured:
    """One calibrated causal pressure response per direction at 48 kHz."""

    def __init__(self, directions, responses):
        self.directions = _rows(directions)
        self.responses = _rows(responses)
        if self.directions.shape != (len(self.responses), 3):
            raise MicrophoneError("one xyz per response")
        lengths = np.linalg.norm(self.directions, axis=1)
        if not np.allclose(lengths, 1, rtol=0, atol=1e-9):
            raise MicrophoneError("expected unit directions")

    def taps(self, directions):
        nearest = np.argmax(directions @ self.directions.T, axis=1)
        return self.responses[nearest]
