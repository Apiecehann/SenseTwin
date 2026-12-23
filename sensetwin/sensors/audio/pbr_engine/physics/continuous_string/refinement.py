"""Refine private histories from the same opening until all probes pass."""

from time import perf_counter

import numpy as np

from .trial import Unresolved


def field_error(coarse, fine, count):
    """Bound RMS material errors via orthogonality and the affine lift."""
    size = (len(fine["time"]), 2, count*3, -1)
    a = coarse["history"][:, :, :-1].reshape(size)
    b = fine["history"][:, :, :-1].reshape(size)
    diff = b.copy()
    diff[..., :a.shape[-1]] -= a
    rms = np.linalg.norm(diff, axis=(2, 3)) / np.sqrt(2)
    delta = abs(fine["history"][:, :, -1] - coarse["history"][:, :, -1])
    return (rms + np.sqrt(count/3)*delta).max(axis=0)


def probes(n, sub, order, tol):
    yield "space", (n//2, sub, order, tol)
    yield "time", (n, sub//2, order, tol)
    yield "history", (n, sub, order-2, tol)
    yield "iteration", (n, sub, order, tol*10000)


def attempt(run, estimate, config):
    t = perf_counter()
    result = run(*config)
    elapsed = perf_counter()-t
    report = dict(config=config, seconds=elapsed, jump=result["jump"].tolist(),
                  iterations=result["iterations"], defect_m=result["defect"])
    for name, settings in probes(*config):
        coarse = run(*settings)
        report[name] = estimate(coarse, result)
    return result, report


def acceptable(report):
    axes = probes(*report["config"])
    return all(not report[key]["failed"] for key, _ in axes)


def audited_attempt(run, estimate, config, attempts):
    try:
        result, report = attempt(run, estimate, config)
    except Unresolved as error:
        attempts.append(dict(config=config, failure=str(error)))
        return None
    attempts.append(report)
    return result if acceptable(report) else None


def refine(run, estimate, bounds, budget, start):
    """Record attempts without exposing rejected pressure or state."""
    attempts = []
    for level in range(budget):
        cfg = start*2**level, 2**(level+1), 6+2*level, 1e-15/(level+1)
        result = audited_attempt(run, estimate, cfg, attempts)
        if result is not None:
            return result, attempts
    raise Unresolved(f"{bounds} {attempts}")
