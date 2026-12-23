"""Refine full distributed histories from one physical opening."""

from dataclasses import dataclass, replace

import numpy as np

from .refinement import field_error
from .trial import Accuracy, Unresolved


@dataclass(frozen=True)
class Resolution:
    modes: int
    solve: Accuracy
    seed: int

    def __post_init__(self):
        if min(self.seed, self.modes, self.solve.order-1) < 1:
            raise ValueError("positive counts and two stages required")

    def finer(self):
        control = self.solve
        increased = replace(control, order=control.order+1,
                            subdivisions=2*control.subdivisions,
                            tolerance=control.tolerance/10)
        return Resolution(2*self.modes, increased, 2*self.seed)

    def probes(self, coarse):
        yield "space", replace(self, modes=coarse.modes)
        yield "patch", replace(self, seed=coarse.seed)
        for key in ("order", "subdivisions", "tolerance"):
            control = replace(self.solve, **{key: getattr(coarse.solve, key)})
            yield key, replace(self, solve=control)


def balance(data):
    delta = data["energy"]-data["energy"][0]
    terms = np.stack((delta, data["heat"], data["drag"],
                      -data["pick_work"], -data["nut_work"]))
    residual = abs(terms.sum(0))
    scale = 1e-13+1e-10*abs(terms[:, -1]).sum()
    return dict(block_fraction=residual[-1]/scale,
                max_balance_j=residual.max(),
                port_j=abs(data["modal"]-data["port"]).max(),
                interface_j=abs(data["interface_error"]).max())


def _event_delta(a, b, times):
    if len(a) != len(b):
        return np.inf
    shift = np.searchsorted(times, a)-np.searchsorted(times, b)
    if np.any(shift):
        return np.inf
    return abs(a-b).max(initial=0.)


def _relative(a, b):
    delta = np.linalg.norm(a-b)
    scale = np.linalg.norm(b)
    if scale:
        return delta/scale
    return np.inf if delta else 0.


def _events(data, other):
    times = data["time"]
    if not np.array_equal(times, other["time"]):
        raise ValueError("observation clock mismatch")
    tracks = zip(data["events"], other["events"], strict=True)
    return max(_event_delta(a, b, times) for a, b in tracks)


def _sample_errors(data, other):
    result = dict(event_s=_events(data, other))
    for key in ("pressure", "bridge"):
        result[key+"_rel"] = _relative(data[key], other[key])
    for key in ("heat", "modal", "storage"):
        result[key+"_j"] = abs(data[key]-other[key]).max()
    return result


def compare(data, other):
    result = _sample_errors(data, other)
    for key in ("pick_work", "nut_work", "second_energy"):
        result[key+"_rel"] = _relative(data[key][-1], other[key][-1])
    result["strain_rel"] = _relative(data["strain"].max(),
                                     other["strain"].max())
    result["phase_rad"] = _phase(data["pressure"], other["pressure"])
    return result


def _phase(a, b):
    spectrum = np.fft.rfft(b)
    peak = 1+abs(spectrum[1:]).argmax()
    return abs(np.angle(np.fft.rfft(a)[peak]*spectrum[peak].conj()))


def _failures(report, limits):
    for axis, metrics in report.items():
        yield from _outside(axis, metrics, limits)


def _outside(axis, metrics, limits):
    for key, value in metrics.items():
        if not value <= limits[key]:
            yield axis, key, value, limits[key]


def _probe(coarse, fine, count):
    delta = compare(fine, coarse)
    error = field_error(coarse, fine, count)
    return dict(delta, displacement_m=error[0], velocity_m_s=error[1])


def _trial(run, coarse, fine, count, limits, report):
    try:
        result = run(fine)
        return _check(run, coarse, fine, count, limits, report, result)
    except Unresolved as error:
        report["failure"] = str(error)
        return None


def _check(run, coarse, fine, count, limits, report, result):
    report["balance"] = balance(result)
    for key, setting in fine.probes(coarse):
        report[key] = _probe(run(setting), result, count)
    failed = list(_failures(report, limits))
    if failed:
        report["failed"] = failed
        return None
    return result


def refine_joint(run, start, budget, count, times, limits):
    """run(config) must replay the same initial motion at every resolution."""
    attempts = []
    for _ in range(budget):
        fine = start.finer()
        report = {}
        attempts.append((fine, report))
        result = _trial(run, start, fine, count, limits, report)
        if result is not None:
            return result, attempts
        start = fine
    raise Unresolved(f"[{times[0]}, {times[-1]}] {attempts}")
