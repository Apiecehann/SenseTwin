"""Nested spectral refinement at reciprocal mechanical ports."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Probe:
    compliance: np.ndarray
    dynamic: np.ndarray
    work: np.ndarray


def _gram(trace, scale):
    return trace.T @ (scale[:, None] * trace)


def response(hz, trace, rate):
    """Undamped Laplace response and work of raised-cosine pulses."""
    omega = 2 * np.pi * np.asarray(hz)
    if not np.all(omega > 0):
        raise ValueError("expected a positive elastic spectrum")
    trace = np.asarray(trace).reshape(len(omega), -1)
    # Re(s) > 0 probes transients without evaluating on resonance.
    rates = rate * np.array([1., 4.])
    compliance = _gram(trace, omega**-2)
    dynamic = [_gram(trace, 1 / (omega**2 + ((.5 + 1j) * r)**2))
               for r in rates]
    # Work after a smooth pulse is half its squared Fourier amplitude
    # at each natural frequency. Use the exact three shifted sinc terms.
    x = omega[None, :] / rates[:, None]
    impulse = .5 * np.sinc(x) + .25 * (np.sinc(x - 1) + np.sinc(x + 1))
    impulse *= 2 * np.pi / rates[:, None]
    work = [_gram(trace, .5 * item**2) for item in impulse]
    return Probe(compliance, np.array(dynamic), np.array(work))


def _error(old, new):
    size = np.linalg.norm(new, axis=(-2, -1))
    delta = np.linalg.norm(new - old, axis=(-2, -1))
    return float(np.max(delta / np.maximum(size, 1.e-100)))


def errors(previous, current):
    return np.array([
        _error(previous.compliance, current.compliance),
        _error(previous.dynamic, current.dynamic),
        _error(previous.work, current.work),
    ])


def _no_extra_check(previous, current):
    return ()


def refine(trial, orders, tolerance=.02, extra=_no_extra_check):
    """Each trial returns the full result, positive Hz and modal traces."""
    sequence = iter(orders)
    basis, hz, trace = trial(next(sequence))
    rate = 2 * np.pi * min(hz)
    previous = response(hz, trace, rate)
    history = []
    for order in sequence:
        result, hz, trace = trial(order)
        current = response(hz, trace, rate)
        residual = np.r_[errors(previous, current), extra(basis, result)]
        history.append((order, residual.tolist()))
        if np.all(residual <= tolerance):
            return basis
        previous = current
        basis = result
    raise ArithmeticError(
        f"unresolved compliance, dynamic response or work: {history}")


def spectral(trial, initial=4):
    """Double complete spectral blocks. Exhaustion is a hard failure."""
    return refine(trial, (initial * 2**level for level in range(10)))


def family_order(frequencies, budget):
    """Order an entire basis or an explicit finite reference experiment."""
    order = np.argsort(frequencies, kind="stable")
    if budget is None or budget >= len(order):
        return order
    edge = frequencies[order[budget - 1]]
    return order[frequencies[order] <= edge * (1 + 1.e-9)]
