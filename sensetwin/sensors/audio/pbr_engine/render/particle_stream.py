"""Causal point source pressure from ordered groups of contact intervals."""
from collections import defaultdict
from dataclasses import dataclass
from math import fsum, pi, sqrt

import numpy as np

from ..core.constants import AIR_IMPEDANCE, SR
from .particle_calibration import fit, independent
from .particle_sources import require


@dataclass(frozen=True)
class Event:
    sample: int
    process: str
    hz: float
    radiated_j: float


def _group(rows, references):
    pools = defaultdict(list)
    batches = []
    for row in rows:
        for drive in row.drives():
            spec = fit(references, drive)
            _collect(drive, spec, pools, batches)
    return batches + _pooled(pools)


def _pooled(pools):
    return [(name, spec, fsum(works))
            for (name, spec), works in pools.items()]


def _collect(drive, spec, pools, batches):
    if drive.process == "bead":
        batches.append((drive.process, spec, drive.work_j))
        return
    pools[drive.process, spec].append(drive.work_j)


def _pulse(mark, joules, rng):
    t = np.arange(mark.samples)
    envelope = np.exp(-t / mark.samples)
    shape = envelope * np.cos(2 * pi * mark.hz * t / SR)
    scale = sqrt(joules * SR * AIR_IMPEDANCE / (4 * pi))
    return rng.choice((-1., 1.)) * scale * shape / np.linalg.norm(shape)


def _events(batch, sample, rng):
    name, spec, work = batch
    count = 1
    if name != "bead":
        count = rng.poisson(spec.events_per_j * work)
    for _ in range(count):
        mark = spec.marks[rng.integers(len(spec.marks))]
        joules = spec.efficiency * work / count
        event = Event(sample, name, mark.hz, joules)
        yield event, _pulse(mark, joules, rng)


def _admit(groups, seen, start, end, references):
    pending = set()
    batches = []
    for sample, rows in sorted(groups.items()):
        require(type(sample) is int and start <= sample < end,
                "sample outside current chunk")
        rows = sorted(rows, key=lambda row: row.identity)
        _check_ids(rows, seen, pending)
        batches.append((sample, _group(rows, references)))
    return pending, batches


def _check_ids(rows, seen, pending):
    for row in rows:
        require(row.identity.strip(), "missing interval identity")
        require(row.identity not in seen and row.identity not in pending,
                "duplicate interval work")
        pending.add(row.identity)


class ParticleStream:
    """Groups use absolute audio sample indices at interval completion."""

    def __init__(self, references, target, seed):
        self.references = independent(references, target)
        self.rng = np.random.default_rng(seed)
        self.cursor = 0
        self.seen = set()
        self.tails = []

    def render(self, samples, groups):
        require(type(samples) is int and samples > 0, "invalid chunk")
        end = self.cursor + samples
        ids, batches = _admit(
            groups, self.seen, self.cursor, end, self.references)
        events = []
        for sample, items in batches:
            for item in items:
                self._schedule(item, sample, events)
        pressure = self._mix(samples)
        self.cursor = end
        self.seen.update(ids)
        return pressure, events

    def _schedule(self, item, sample, events):
        for event, pulse in _events(item, sample, self.rng):
            events.append(event)
            self.tails.append((sample - self.cursor, pulse))

    def _mix(self, samples):
        # Accumulate power in event order, retaining the strongest sign.
        power = np.zeros(samples)
        dominant = np.zeros(samples)
        tails = []
        for offset, pulse in self.tails:
            part = pulse[:samples - offset]
            region = slice(offset, offset + len(part))
            power[region] += part ** 2
            old = dominant[region]
            old[:] = np.where(np.abs(part) > np.abs(old), part, old)
            if len(part) < len(pulse):
                tails.append((0, pulse[len(part):]))
        self.tails = tails
        return np.sign(dominant) * np.sqrt(power)
