"""Transactional CPU measurement for one completed physical interval."""

from dataclasses import dataclass
from math import fsum, pi
from operator import index
from typing import Mapping, NamedTuple

import numpy as np

from ..physics.prefix_balance import Bank, Interaction, Modal, Work
from .native_batch import NativeBatch, PbrJobKind, make_job


@dataclass(frozen=True)
class BankInput:
    """Native mode rows, radiation resistance and prior [q, v] rows."""

    modes: np.ndarray
    radiation: np.ndarray
    initial: np.ndarray


class Drive(NamedTuple):
    """Generalized forces in N, each shaped (modes, samples)."""

    normal: np.ndarray
    friction: np.ndarray


class Measurement(NamedTuple):
    banks: tuple[tuple[Bank, Modal], ...]
    terminal: dict[Bank, np.ndarray]
    motion: dict | None = None


def _count(value):
    count = index(value)
    if not 0 < count <= np.iinfo(np.int32).max:
        raise ValueError("expected positive int32 dimension")
    return count


def _array(value, shape):
    if np.shape(value) != shape or np.iscomplexobj(value):
        raise ValueError(f"expected real array of shape {shape}")
    return np.require(value, dtype=np.float64, requirements=["C", "A"])


def _opening(modes, initial):
    q, v = initial
    omega = (2 * pi) * modes[:, 0]
    return fsum(.5 * modes[:, 2] * (v * v + omega * omega * q * q))


def _forces(key, drives, count, samples):
    forces = np.empty((len(drives), 2, count, samples))
    for i, (event, drive) in enumerate(drives.items()):
        if key[0] != event[0]:
            raise ValueError("cross-world drive")
        forces[i] = _array(drive, (2, count, samples))
    return forces


@dataclass
class _Pending:
    job: object
    events: tuple[Interaction, ...]
    opening: float
    rows: np.ndarray
    terminal: np.ndarray


def _empty(drives, samples, initial, rate):
    # Every projected drive and state has zero coordinates.
    if not 0 < rate < np.inf:
        raise ValueError("invalid sample rate")
    rows = np.zeros((5 + 2 * len(drives), samples))
    return _Pending(None, tuple(drives), 0., rows, initial.copy())


def _prepare(key, bank, drives, samples, rate):
    count = len(bank.modes)
    modes = _array(bank.modes, (count, 4))
    radiation = _array(bank.radiation, (count,))
    initial = _array(bank.initial, (2, count))
    sources = len(drives) * 2
    forces = None
    if sources:
        _count(sources)
        forces = _forces(key, drives, count, samples)
    if not count:
        return _empty(drives, samples, initial, rate)
    _count(count)
    rows = np.full((5 + sources, samples), np.nan)
    terminal = np.full_like(initial, np.nan)
    job = make_job(
        PbrJobKind.SHARED_WORK, sample_rate=rate,
        modes=modes, n_modes=count, n_samples=samples, radiation=radiation,
        initial=initial, forces=forces, n_sources=sources,
        prefixes=rows, terminal=terminal)
    return _Pending(job, tuple(drives), _opening(modes, initial),
                    rows, terminal)


def _check_energies(rows):
    if np.any(rows[[0, 2, 3]] < 0):
        raise ValueError("negative bank energy")
    if np.any(np.diff(rows[2:4]) < 0):
        raise ValueError("decreasing cumulative radiation or loss")


def _balance(rows, opening):
    _check_energies(rows)
    energy, total, radiation, loss, residual = rows[:5]
    scale = np.maximum(opening, np.abs(rows[5:]).max(axis=0, initial=0.))
    scale = np.maximum(scale, rows[[0, 2, 3]].max(axis=0))
    attributed = rows[5:].sum(axis=0)
    error = energy - opening - attributed + radiation + loss
    deviations = np.abs([residual, total - attributed, error])
    if not np.all(deviations <= 2e-11 * scale):
        raise ValueError("unbalanced shared work")


def _claim(pending):
    rows = pending.rows
    if not all(np.isfinite(a).all() for a in (rows, pending.terminal)):
        raise ValueError("invalid shared work result")
    _balance(rows, pending.opening)
    pairs = rows[5:, -1].reshape(-1, 2)
    sources = tuple(zip(pending.events, (Work(*map(float, p)) for p in pairs)))
    return Modal(*map(float, rows[[0, 2, 3], -1]), sources)


def _check_support(batch):
    """Distinguish a rejected request from an incompatible generic ABI."""
    bank = BankInput(np.array([[1000., .2, 1., 1.]]),
                     np.ones(1), np.zeros((2, 1)))
    probe = _prepare((0, "probe"), bank, {}, 1, 48000.)
    try:
        batch.run([probe.job])
    except ValueError as error:
        path = getattr(batch.sdt_so, "_name", "native PBR library")
        raise ValueError(
            f"{path} rejected a valid SHARED_WORK probe ({error}). "
            "Rebuild with python scripts/build_native.py and restart "
            "with the rebuilt library."
        ) from error


def _submit(batch, jobs):
    try:
        batch.run(jobs)
    except ValueError:
        if isinstance(batch, NativeBatch):
            _check_support(batch)
        raise


def measure_shared(
    batch: NativeBatch,
    banks: Mapping[Bank, BankInput],
    drives: Mapping[Bank, Mapping[Interaction, Drive]],
    *, samples: int, sample_rate: float,
) -> Measurement:
    """Measure every supplied bank, advancing undriven banks in silence."""
    samples = _count(samples)
    if not drives.keys() <= banks.keys():
        raise ValueError("unknown driven bank")
    pending = {
        key: _prepare(key, bank, drives.get(key, {}), samples, sample_rate)
        for key, bank in banks.items()
    }
    jobs = [p.job for p in pending.values() if p.job is not None]
    if jobs:
        _submit(batch, jobs)
    claims = tuple((key, _claim(p)) for key, p in pending.items())
    return Measurement(claims, {k: p.terminal for k, p in pending.items()})
