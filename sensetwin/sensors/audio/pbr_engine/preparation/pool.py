"""Bounded unordered compilation with ordered, all-or-nothing results."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter


def default_workers() -> int:
    """Avoid measured GIL contention unless a caller injects workers."""
    return 1


def worker_count(workers) -> int:
    """Validate an injectable worker count without accepting booleans."""
    if workers is None:
        return default_workers()
    if type(workers) is not int or workers <= 0:
        raise ValueError("workers must be a positive integer")
    return workers


def compile_sources(active, operation, *, workers=None):
    """Return source-index-ordered results and bounded compile diagnostics."""
    started = perf_counter()
    count = worker_count(workers) if active else 0
    results = [None] * len(active)
    if active:
        results = (_run_serial(active, operation) if count == 1 else
                   _run_ordered(active, operation, count, results))
    elapsed = perf_counter() - started
    return tuple(results), {"compile_s": elapsed, "workers": count}


def _run_serial(active, operation):
    return [operation(item) for item in active]


def _run_ordered(active, operation, count, results):
    with ThreadPoolExecutor(max_workers=count) as executor:
        futures = {}
        try:
            futures = _submit(executor, active, operation)
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        except BaseException:
            _cancel(futures)
            raise
    return results


def _submit(executor, active, operation):
    return {executor.submit(operation, item): index
            for index, item in enumerate(active)}


def _cancel(futures):
    for future in futures:
        future.cancel()
