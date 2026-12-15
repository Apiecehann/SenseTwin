"""Queue-first completion and bounded cleanup for benchmark workers."""
from __future__ import annotations

from queue import Empty


EXIT_GRACE_SECONDS = 5.0
QUEUE_POLL_SECONDS = 0.1


def cleanup_worker(process):
    """Allow normal exit, then terminate or kill only lingering workers."""
    process.join(EXIT_GRACE_SECONDS)
    if process.is_alive():
        process.terminate()
        process.join(EXIT_GRACE_SECONDS)
        if process.is_alive():
            process.kill()
            process.join(EXIT_GRACE_SECONDS)


def _queue_wait_outcome(queue, process, started, deadline, clock):
    now = clock()
    elapsed = now - started
    if now >= deadline:
        error = "benchmark worker timed out without returning a result"
        return {"ok": False, "error": error}, elapsed, True
    if process.is_alive():
        return None
    return _exited_outcome(queue, process, elapsed)


def _exited_outcome(queue, process, elapsed):
    payload = _poll_queue(queue, 0.0)
    if payload is not None:
        return payload, elapsed, False
    error = (
        "benchmark worker exited without returning a result "
        f"(exit code {process.exitcode})")
    return {"ok": False, "error": error}, elapsed, False


def _poll_queue(queue, timeout):
    try:
        return queue.get(timeout=timeout)
    except Empty:
        return None
    except Exception as error:
        message = f"benchmark worker result queue failed: {error}"
        return {"ok": False, "error": message}


def wait_for_payload(queue, process, started, deadline, clock):
    """Receive completion promptly without waiting for process teardown."""
    outcome = None
    while outcome is None:
        remaining = deadline - clock()
        payload = _poll_queue(
            queue, max(0.0, min(remaining, QUEUE_POLL_SECONDS)))
        if payload is not None:
            return payload, clock() - started, False
        outcome = _queue_wait_outcome(
            queue, process, started, deadline, clock)
    return outcome


def execute_worker(process, queue, sampler, cap_seconds, clock):
    """Measure completion at queue receipt, independently of worker exit."""
    started = clock()
    process.start()
    sampler.start()
    try:
        payload, elapsed, timed_out = wait_for_payload(
            queue, process, started, started + cap_seconds, clock)
    finally:
        try:
            samples = sampler.stop_sampling()
        finally:
            cleanup_worker(process)
    return elapsed, timed_out, samples, payload
