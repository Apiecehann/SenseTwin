"""The wait this tier answers itself: one bounded, polled RTX step.

ovrtx's synchronous ``step()`` waits for its operation with no timeout, so a render whose operation never signals
parks the calling process for ever. :class:`_BoundedStep` stands where that context's own renderer stands, answers
every call but ``step``, and reports a stall as a value rather than waiting on it (``docs/sim/README.md``).
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping
from typing import Any


STEP_BUDGET_S = 72.0
"""How long one camera's RTX step may wait for its operation before this tier calls it stuck [s].

Three times the round it bounds, which is the rule rather than a round number: measured with
``tests/integration/test_renderer_backends.py``'s own two-view scene on this box, one round's two steps complete in
**1.30** and **0.18** s and the round end to end takes about **14** s, a test of that file takes about **24** s, and a
stalled step's own counters sit at ``Materials = 0/6`` with ``progress`` **0.0** for as long as anyone watches it
(``docs/sim/README.md``). A legitimate cold render therefore has about 55x its step and 3x its round in hand,
while a render that has stopped is reported in a little over a minute instead of never.
"""

STEP_POLL_S = 5.0
"""How often a bounded step asks its operation for its own status [s] - the interval §11's counters were read at."""


class _StepStalled(BaseException):
    """A step operation that had not completed inside its budget.

    A ``BaseException`` rather than an ``Exception``, and deliberately: the vendored ``OVRTXRenderer.render`` wraps its
    step in ``except Exception`` and logs whatever it catches, which for a render that has stopped would deliver a stale
    frame as a warning. This crosses that boundary and :meth:`MultiViewOVRTXRenderer.render` turns it into the error a
    caller can act on.
    """


class _BoundedStep:
    """The renderer this context is, with one method replaced: its step waits inside a budget.

    ``OVRTXRenderer.render`` calls ``self._renderer.step(...)``, and ovrtx's ``step()`` is
    ``step_async().wait().fetch()`` with ``wait()`` untimed - ``OVRTX_TIMEOUT_INFINITE``, which an operation that never
    signals answers never. This stands where that renderer stands and forwards every other call to it, so the frames,
    the bindings and the teardown stay the vendored code's; only the wait is this tier's, and it is bounded, polled for
    its own counters, and reported (``docs/sim/README.md``).
    """

    def __init__(self, inner: Any, log_path: str, cameras: Mapping[str, str], budget_s: float = STEP_BUDGET_S) -> None:
        """Wraps the one renderer this context is.

        Args:
            inner: The ``ovrtx.Renderer`` the vendored constructor built for this backend.
            log_path: That runtime's own log file, which is where a stall is explained rather than reported.
            cameras: Which camera each render product belongs to, for the message a stall raises. Read when a stall is
                reported rather than when this wraps, so a camera that arrives later is in it by then.
            budget_s: How long one step may wait [s]; the module's own measurement is :data:`STEP_BUDGET_S`.
        """
        self._inner = inner
        self._log_path = log_path
        self._cameras = cameras
        # Cold driver shader compilation can outlast the usual step budget.
        # Keep the existing bound unless the operator requests a longer run.
        self._budget_s = float(os.getenv("SENSETWIN_OVRTX_STEP_TIMEOUT_S", str(budget_s)))
        if not math.isfinite(self._budget_s) or self._budget_s <= 0:
            raise ValueError("SENSETWIN_OVRTX_STEP_TIMEOUT_S must be finite and positive")
        self.stalled: str | None = None

    def __getattr__(self, name: str) -> Any:
        """Forwards every call but :meth:`step` to the renderer ovrtx built."""
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)

    def step(
        self,
        render_products: Any,
        delta_time: float,
        **kwargs: Any,
    ) -> Any:
        """Steps the renderer, waiting no longer than the budget, and answers what the vendored ``step`` answers.

        Both halves of the vendored ``step_async().wait().fetch()`` are bounded: the operation's own wait here, and the
        result's fetch below, because either can be the call that never returns - ``wait()`` and ``fetch()`` both map an
        absent timeout to ``OVRTX_TIMEOUT_INFINITE``. A context that has already stalled is answered without enqueuing
        anything at all: measured, the enqueue after a stall is itself a call that does not return, and it is the one
        call of this chain that no budget here covers.

        Keyword arguments are forwarded to ``step_async``. IsaacLab's OVStage path uses this for its write ordinal;
        the legacy path passes none.
        """
        if self.stalled is not None:
            raise _StepStalled(self.stalled)
        operation = self._inner.step_async(
            render_products,
            delta_time,
            **kwargs,
        )
        started = time.monotonic()
        return self._wait_for_capture(
            operation,
            started,
            render_products,
        )

    def _wait_for_capture(
        self,
        operation: Any,
        started: float,
        render_products: Any,
    ) -> Any:
        """Poll until this step produces a fetchable operation."""
        while True:
            pending = self._poll(operation, started, render_products)
            if pending is not None:
                return self._fetch(
                    operation,
                    pending,
                    started,
                    render_products,
                )

    def _poll(
        self,
        operation: Any,
        started: float,
        render_products: Any,
    ) -> Any:
        """Wait one bounded polling interval and return a completed operation."""
        left = self._remaining(started)
        if left <= 0.0:
            self._raise_stalled(operation, render_products)
        return operation.wait(
            timeout_ns=int(min(left, STEP_POLL_S) * 1e9),
        )

    def _fetch(
        self,
        operation: Any,
        pending: Any,
        started: float,
        render_products: Any,
    ) -> Any:
        """Fetch the products of a completed operation within the budget."""
        left = self._remaining(started)
        products = pending.fetch(timeout_ns=max(0, int(left * 1e9)))
        if products is None:
            self._raise_stalled(operation, render_products)
        self.stalled = None
        return products

    def _remaining(self, started: float) -> float:
        """Return the remaining step budget."""
        return self._budget_s - (time.monotonic() - started)

    def _raise_stalled(self, operation: Any, render_products: Any) -> None:
        """Record and raise a step that exhausted its budget."""
        self.stalled = self._report(
            operation,
            self._budget_s,
            render_products,
        )
        raise _StepStalled(self.stalled)

    def _report(self, operation: Any, waited_s: float, render_products: Any) -> str:
        """Returns what is known about a step that has not completed: the camera, its counters, and the last fatal."""
        stepped = ", ".join(sorted(self._cameras.get(product, str(product)) for product in render_products))
        counters = "no counters"
        try:
            status = operation.query_status()
            named = ", ".join(f"{counter.name} = {counter.current}/{counter.total}" for counter in status.counters)
            counters = f"progress {status.progress}, {named}" if named else f"progress {status.progress}, no counters"
        except Exception:  # noqa: BLE001  # a diagnostic must not replace the error it describes
            counters = "its status could not be read"
        return (
            f"the ovrtx step of {stepped} did not complete in {waited_s:.0f} s "
            f"({counters}; {_last_fatal_line(self._log_path)})"
        )


def _last_fatal_line(log_path: str) -> str:
    """Returns the RTX runtime's own last fatal or error line, or says that its log has none to read.

    That log is the only place this failure is explained, and it belongs to the runtime rather than to this tier:
    ``log_file_path`` defaults to ``<system temp>/ovrtx_renderer.log``, one file per machine rewritten by every process
    that starts (``docs/sim/README.md``).
    """
    try:
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            lines = [line.strip() for line in handle if "[Fatal]" in line or "[Error]" in line]
    except OSError:
        return f"the renderer's log {log_path} could not be read"
    if not lines:
        return f"the renderer's log {log_path} carries no fatal line"
    return f"the renderer's log ends at {lines[-1]!r}"
