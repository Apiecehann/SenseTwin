"""Bounded deterministic parallel evaluation of friction listener gains."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, replace
from itertools import islice
from threading import local

import numpy as np

from ..physics.posed_radiation import PosedRadiationSource
from ..physics.radiation_cache import ComponentRadiationCache

_MAX_WORKERS = 4
_WORKER_CACHE = local()


@dataclass(frozen=True)
class BankGainJob:
    """One ordered bank window whose gains may be computed independently."""

    bank: object
    drive: np.ndarray
    drive_start: int
    start: int
    stop: int
    margin: int


def render_gain_jobs(renderer, prepared, audio, workers, bank_window,
                     local_gains, render_local) -> None:
    """Compute gains with bounded workers, then render in source/bank order.

    ``workers`` is an explicit per-call switch from 1 through 4. The value 1
    retains the original serial path and its shared component cache. Parallel
    workers receive a copy of the caller's complete contextvars context and use
    thread-local component caches; only the calling thread writes ``audio``.
    """
    _require_workers(workers)
    jobs = _gain_jobs(prepared, bank_window)
    if workers == 1 or len(jobs) < 2:
        _render_serial(renderer, audio, jobs, local_gains, render_local)
        return
    _render_parallel(renderer, audio, jobs, workers, local_gains, render_local)


def _require_workers(workers) -> None:
    message = "friction render workers must be an integer from 1 through 4"
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise ValueError(message)
    if not 1 <= workers <= _MAX_WORKERS:
        raise ValueError(message)


def _gain_jobs(prepared, bank_window) -> list[BankGainJob]:
    jobs = []
    for item in prepared.sources:
        jobs.extend(_item_jobs(item, prepared.n_samples, bank_window))
    return jobs


def _item_jobs(item, n_samples, bank_window) -> list[BankGainJob]:
    jobs = []
    for bank in item.banks:
        window = bank_window(
            bank.bank, bank.drive, bank.start, n_samples)
        if window is not None:
            start, stop, margin = window
            jobs.append(BankGainJob(
                bank.bank, bank.drive, bank.start, start, stop, margin))
    return jobs


def _render_serial(renderer, audio, jobs, local_gains, render_local) -> None:
    for job in jobs:
        gains = local_gains(
            job.bank, job.start, job.stop, job.drive_start, job.margin)
        _render_job(renderer, audio, job, gains, render_local)


def _render_parallel(renderer, audio, jobs, workers, local_gains,
                     render_local) -> None:
    remaining = iter(jobs)
    with ThreadPoolExecutor(
            max_workers=min(workers, len(jobs)),
            thread_name_prefix="sensetwin-friction") as pool:
        pending = deque(_submit_initial(pool, remaining, workers, local_gains))
        try:
            _drain(pool, pending, remaining, renderer, audio, local_gains,
                   render_local)
        except BaseException:
            _cancel(pending)
            raise


def _submit_initial(pool, remaining, workers, local_gains):
    return [(job, _submit(pool, job, local_gains))
            for job in islice(remaining, workers)]


def _drain(pool, pending, remaining, renderer, audio, local_gains,
           render_local) -> None:
    while pending:
        job, future = pending.popleft()
        gains = future.result()
        _render_job(renderer, audio, job, gains, render_local)
        following = next(remaining, None)
        if following is not None:
            pending.append((following, _submit(pool, following, local_gains)))


def _submit(pool, job, local_gains):
    context = copy_context()
    return pool.submit(context.run, _compute_job, job, local_gains)


def _compute_job(job, local_gains):
    bank = _isolated_bank(job.bank)
    return local_gains(
        bank, job.start, job.stop, job.drive_start, job.margin)


def _isolated_bank(bank):
    source = bank.radiation_source
    if not isinstance(source, PosedRadiationSource) or source.cache is None:
        return bank
    cache = getattr(_WORKER_CACHE, "value", None)
    if cache is None:
        cache = ComponentRadiationCache()
        _WORKER_CACHE.value = cache
    return replace(bank, radiation_source=replace(source, cache=cache))


def _render_job(renderer, audio, job, gains, render_local) -> None:
    render_local(
        renderer, job.bank, job.drive, audio, job.drive_start,
        job.start, job.stop, job.margin, gains)


def _cancel(pending) -> None:
    for _job, future in pending:
        future.cancel()
