"""Fit conditional event marks and efficiencies from isolated recordings."""
from dataclasses import dataclass
from math import isfinite

from ..core.constants import AUDIO_BAND_HZ
from .particle_sources import Drive, require


@dataclass(frozen=True)
class Mark:
    hz: float
    samples: int

    def __post_init__(self):
        require(0 < self.hz <= AUDIO_BAND_HZ, "unsupported source band")
        require(type(self.samples) is int and self.samples >= 2,
                "invalid pulse length")


@dataclass(frozen=True)
class Reference:
    recording: str
    drive: Drive
    radiated_j: float
    marks: tuple[Mark, ...]

    def validate(self):
        require(self.recording.strip(), "recording provenance required")
        require(0. < self.drive.work_j < float("inf"), "invalid work")
        require(0. <= self.radiated_j <= self.drive.work_j, "invalid yield")
        require(bool(self.marks) == bool(self.radiated_j), "missing events")
        require(0. < self.drive.speed_m_s < float("inf"), "invalid speed")
        require(all(isinstance(m, Mark) for m in self.marks), "invalid mark")
        if self.drive.process == "bead":
            require(len(self.marks) == 1, "one mark per resolved impact")


@dataclass(frozen=True)
class Fit:
    efficiency: float
    events_per_j: float
    marks: tuple[Mark, ...]


def _same_regime(a, b):
    return a.process == b.process and a.radius_m == b.radius_m


def fit(references, drive):
    rows = [r for r in references if _same_regime(r.drive, drive)]
    require(rows, "no independent calibration for mechanism and size")
    speeds = [r.drive.speed_m_s for r in rows]
    require(min(speeds) <= drive.speed_m_s <= max(speeds),
            "speed outside calibration")
    marks = tuple(m for r in rows for m in r.marks)
    work = sum(r.drive.work_j for r in rows)
    require(marks and isfinite(work), "unusable calibration")
    yield_j = sum(r.radiated_j for r in rows)
    return Fit(yield_j / work, len(marks) / work, marks)


def independent(references, target):
    require(target.strip(), "target recording required")
    rows = tuple(references)
    require(rows, "independent calibration required")
    for row in rows:
        row.validate()
        require(row.recording != target, "target leakage")
    return rows
