"""Bound synchronous native OVRTX submissions and share a preview step."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


STEP_BUDGET_S = 72.0
"""Cold renders can take much longer than warm frames [s]."""

STEP_POLL_S = 5.0
"""Maximum interval between operation status checks [s]."""


class _StepStalled(BaseException):
    """Cross upstream Exception handlers that would return stale frames."""


@dataclass
class _JointStep:
    """Extra products for one synchronous step and its borrowed result."""

    paths: set[str]
    delta_time: float
    outputs: Any = None


class _BoundedStep:
    """Forward native operations and bound synchronous wait and fetch."""

    def __init__(
        self,
        inner: Any,
        log_path: str,
        cameras: Mapping[str, str],
        budget_s: float = STEP_BUDGET_S,
    ) -> None:
        self.joint: _JointStep | None = None
        self._inner = inner
        self._log_path = log_path
        self._cameras = cameras
        # Cold driver shader compilation can outlast the usual step budget.
        # Keep the existing bound unless the operator requests a longer run.
        self._budget_s = float(
            os.getenv("SENSETWIN_OVRTX_STEP_TIMEOUT_S", str(budget_s))
        )
        if not math.isfinite(self._budget_s) or self._budget_s <= 0:
            raise ValueError(
                "SENSETWIN_OVRTX_STEP_TIMEOUT_S must be finite and positive"
            )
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
        """Forward the ordinal and join only the requested camera step."""
        if self.stalled is not None:
            raise _StepStalled(self.stalled)
        joint = self.joint
        if joint is None:
            return self._submit(render_products, delta_time, **kwargs)
        self.joint = None
        joint.outputs = self._submit(
            joint.paths.union(render_products), joint.delta_time, **kwargs
        )
        return joint.outputs

    def _submit(
        self, render_products: Any, delta_time: float, **kwargs: Any
    ) -> Any:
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
        """Wait one polling interval and return a completed operation."""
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

    def _report(
        self, operation: Any, waited_s: float, render_products: Any
    ) -> str:
        """Report the cameras, native counters and last logged failure."""
        stepped = ", ".join(sorted(
            self._cameras.get(product, str(product))
            for product in render_products
        ))
        try:
            status = operation.query_status()
            named = ", ".join(
                f"{counter.name} = {counter.current}/{counter.total}"
                for counter in status.counters
            )
            counters = f"progress {status.progress}, {named or 'no counters'}"
        except Exception:  # noqa: BLE001
            counters = "its status could not be read"
        return (
            f"the ovrtx step of {stepped} "
            f"did not complete in {waited_s:.0f} s "
            f"({counters}; {_last_fatal_line(self._log_path)})"
        )


def _last_fatal_line(log_path: str) -> str:
    """Report the last failure in the shared native log."""
    try:
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            lines = [
                line.strip() for line in handle
                if "[Fatal]" in line or "[Error]" in line
            ]
    except OSError:
        return f"the renderer's log {log_path} could not be read"
    if not lines:
        return f"the renderer's log {log_path} carries no fatal line"
    return f"the renderer's log ends at {lines[-1]!r}"
