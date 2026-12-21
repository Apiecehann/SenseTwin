"""Optional rigid work over validated, immutable contact increments."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import fsum

import numpy as np

from .automatic_contact_points import MOTION
from .automatic_contact_solve import loaded_points
from .pbr_engine.core.contact_work import impulse_work_j

LEVELS = ("off", "summary", "trace")


def add_option(parser):
    parser.add_argument(
        "--rigid-work", choices=LEVELS, default="off",
        help="Report signed rigid work by pair or committed substep.")


def begin(level):
    if level not in LEVELS:
        raise ValueError("invalid rigid work diagnostic level")
    if level != "off":
        return Report(level)


@dataclass(frozen=True)
class Report:
    """Copy only pair totals and prepend trace blocks on a staged update."""

    level: str
    totals: dict = field(default_factory=dict)
    history: tuple = ()
    available: bool = True
    samples: int = 0
    time_s: float = 0.

    def advance(self, bindings):
        current = self
        for binding in bindings:
            current = current.capture(
                binding.contact_points(), binding.sample_index)
        return current

    def capture(self, data, sample):
        if data is None:
            return Report(self.level, self.totals, self.history, False,
                          self.samples + 1, self.time_s)
        totals = self.totals.copy()
        work = _work(data)
        history = self.history
        ends = _ends(data, self.time_s)
        if self.level == "trace":
            rows = _trace(data, work, totals, sample, ends)
            history = history, rows
        else:
            _reduce(data, work, totals, range(len(data["world"])))
        missing = _invalid(data, totals)
        ready = all((self.available, work is not None, not missing))
        return Report(self.level, totals, history, ready,
                      self.samples + 1, float(ends[-1]))

    def result(self):
        ready = self.available and self.samples > 0
        result = dict(level=self.level, available=ready,
                      pairs=[_pair(k, v) for k, v in sorted(
                          self.totals.items())])
        if self.level == "trace":
            result["substeps"] = _ordered(self.history)
        return result


def _ordered(history):
    blocks = []
    while history:
        history, block = history
        blocks.append(block)
    return [row for block in reversed(blocks) for row in block]


def _work(data):
    if not set(MOTION).issubset(data):
        return None
    try:
        with np.errstate(all="ignore"):
            return impulse_work_j(data)
    except (ValueError, ArithmeticError):
        return None


def _sum(values):
    if any(value is None for value in values):
        return None
    try:
        return tuple(map(fsum, zip(*values, strict=True)))
    except OverflowError:
        return None


def _ends(data, start):
    if "substep_time_s" in data:
        return data["substep_time_s"]
    return start + np.cumsum(data["duration_s"])


def _reduce(data, work, totals, indices):
    groups = defaultdict(list)
    for i in indices:
        a, b = int(data["shape0"][i]), int(data["shape1"][i])
        key = int(data["world"][i]), (min(a, b), max(a, b))
        groups[key].append(i)
    return _totals(work, totals, groups)


def _totals(work, totals, groups):
    values = {}
    for key, ids in groups.items():
        value = None if work is None else _sum(work[ids])
        prior = totals.get(key, (0.,) * 4)
        totals[key] = _sum((prior, value))
        values[key] = (ids, value)
    return values


def _pair(key, value):
    world, shapes = key
    row = dict(world=world, shapes=list(shapes))
    if value is None:
        return dict(row, available=False)
    try:
        return dict(row, available=True, normal_j=value[0],
                    friction_j=fsum(value[1:]), net_j=fsum(value))
    except OverflowError:
        return dict(row, available=False)


def _trace(data, work, totals, sample, ends):
    loaded = loaded_points(data)
    first = 0
    invalid = 0
    rows = []
    for i, count in enumerate(data["point_count"]):
        stop = first + int(count)
        groups = _reduce(data, work, totals, range(first, stop))
        pairs = [dict(_pair(key, value),
                      zero_load=not loaded[ids].any(),
                      contact=_contact(data, ids))
                 for key, (ids, value) in groups.items()]
        invalid = _missing(data, i, invalid, pairs)
        rows.append(dict(sample_index=sample, substep=i,
                         end_s=float(ends[i]), pairs=pairs))
        first = stop
    return rows


def _contact(data, ids):
    # A missing row or zero force alone cannot certify separation.
    gap = data.get("signed_gap_m")
    if not _valid_gap(data, gap, ids):
        return "unknown"
    return "separated" if np.all(gap[ids] > 0) else "contact"


def _identity(data, i):
    a, b = data["fault_shape0"][i], data["fault_shape1"][i]
    return int(data["fault_world"][i]), (int(a), int(b))


def _invalid(data, totals):
    count = len(data.get("fault_code", ()))
    for i in range(count):
        if data["fault_code"][i] != 5:
            totals[_identity(data, i)] = None
    return count


def _missing(data, step, first, pairs):
    if "fault_count" not in data:
        return first
    stop = first + int(data["fault_count"][step])
    for i in range(first, stop):
        row = _pair(_identity(data, i), None)
        pairs.append(dict(row, contact="unknown",
                          fault_code=int(data["fault_code"][i])))
    return stop


def _valid_gap(data, gap, ids):
    if "gap_valid" in data and not data["gap_valid"][ids].all():
        return False
    return _finite_gap(gap, data["shape0"].shape, ids)


def _finite_gap(gap, shape, ids):
    if getattr(gap, "shape", None) != shape:
        return False
    return gap.dtype.kind == "f" and np.isfinite(gap[ids]).all()
