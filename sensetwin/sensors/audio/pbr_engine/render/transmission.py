"""Carried contact extension and signed work on the accepted trajectory."""

from dataclasses import dataclass, field
from math import fsum

import numpy as np

from ..core.constants import SR
from .shared_work import Drive


@dataclass(frozen=True)
class Stored:
    link: object
    extension_m: float

    @property
    def energy_j(self):
        return .5 * self.link.stiffness * self.extension_m**2


@dataclass(frozen=True)
class Trace:
    link: object
    opening_m: float
    force_n: np.ndarray
    displacement_m: np.ndarray
    modal_work_j: dict

    @property
    def loss_j(self):
        dx = self.displacement_m[:self.link.active]
        return self.link.damping * SR * (dx @ dx)

    @property
    def end(self):
        return Stored(self.link, self._extension()[-1])

    def _extension(self):
        return np.cumsum(np.r_[self.opening_m, self.displacement_m])

    def check(self):
        count = self.link.active
        dx = self.displacement_m[:count]
        force = self.force_n[:count]
        e = self._extension()
        potential = .5 * self.link.stiffness * e[:count + 1]**2
        loss = self.link.damping * SR * np.cumsum(dx**2)
        work = np.cumsum(force * dx)
        transfer = sum(self.modal_work_j.values())
        scale = sum(abs(v[:count]) for v in self.modal_work_j.values())
        scale += loss + potential[0] + potential[1:]
        residual = work + np.diff(potential).cumsum() + loss
        errors = np.maximum(abs(residual), abs(transfer[:count] - work))
        if not np.all(errors <= 2e-11 * scale):
            raise ValueError("unbalanced transmission")
        if self.force_n[count:].any():
            raise ValueError("transmission after separation")


@dataclass
class Transmission:
    opening: dict = field(default_factory=dict)
    traces: dict = field(default_factory=dict)
    external: dict = field(default_factory=dict)

    @property
    def closing(self):
        return {key: t.end for key, t in self.traces.items()
                if t.link.active == len(t.force_n)}

    @property
    def parameter_j(self):
        # Enter at fixed prior extension. A mid-step expiration drops k
        # to zero at the last active sample's closing extension.
        return fsum(self._changes())

    def _changes(self):
        for key, stored in self.opening.items():
            k = self.traces[key].link.stiffness if key in self.traces else 0.
            yield .5 * (k - stored.link.stiffness) * stored.extension_m**2
        yield from self._releases()

    def _releases(self):
        for trace in self.traces.values():
            if trace.link.active < len(trace.force_n):
                e = trace._extension()[trace.link.active]
                yield -Stored(trace.link, e).energy_j

    @property
    def loss_j(self):
        return fsum(t.loss_j for t in self.traces.values())

    def combined(self, drives):
        """Total forces for diagnostic playback only."""
        result = {key: dict(sources) for key, sources in drives.items()}
        for t in self.traces.values():
            event = t.link.event
            for key, row in t.link.pickup.items():
                current = result[key][event]
                force = current.normal + np.outer(row, t.force_n)
                result[key][event] = Drive(force, current.friction)
        return result
