"""Normal impulse ownership and classification on the session clock."""
from dataclasses import dataclass

from .point_binding import BoundPoint


@dataclass(frozen=True, slots=True)
class NormalIncrement:
    sample_index: int
    start_s: float
    end_s: float
    onset_s: float
    point: BoundPoint
    impulse_ns: float
    unloaded_before: bool

    @property
    def identity(self):
        return self.sample_index, self.point.ordinal


@dataclass(frozen=True, slots=True)
class CompletedStep:
    start_s: float
    end_s: float
    increments: tuple[NormalIncrement, ...]
    unknown: tuple[tuple[tuple, float], ...] = ()


@dataclass(frozen=True, slots=True)
class Classification:
    onset_s: float
    available_s: float
    identities: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class NormalCapture:
    sample_index: int
    steps: tuple[CompletedStep, ...]
    classifications: tuple[Classification, ...]
