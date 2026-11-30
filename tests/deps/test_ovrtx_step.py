"""The wait this tier answers itself: a bounded step, the stall it raises, and what that error carries.

Split out of ``test_ovrtx_backend.py``, which keeps the backend's own declarations. A step inside its budget answers
what the vendored ``step`` answers, one that never completes or whose result never arrives is reported rather than
waited on, a stalled context is not enqueued to again, and the stall reaches the caller through the vendored
``render``.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("pxr.Usd")  # first: the runtime publishes its own USD plugin paths (docs/01-dependencies §4)
pytest.importorskip("ovrtx")
pytest.importorskip("isaaclab_ov")

from deps import ovrtx_renderer  # noqa: E402
from deps.ovrtx_renderer import MultiViewOVRTXRenderer  # noqa: E402

from _ovrtx_scene import (
    WRIST_PRIM,
    WRIST_PRODUCT,
    WRIST_REL,
    _RecordingRuntime,
    _spec,
    front,
    runtime,
)


# The wait this tier answers itself.

WRIST_NAME = {WRIST_PRODUCT: WRIST_PRIM}
"""The product-to-camera map a stall is reported through, which is the backend's own and one entry per camera."""


class _NeverCompletes:
    """An ovrtx operation that has not finished, which is what a stalled step is waiting on.

    Its status is the measurement the budget exists for: an operation whose counters sit still while somebody waits
    (``docs/01-dependencies`` §11). ``wait`` answers after a moment and returns ``None`` — ovrtx's own spelling of a
    timeout — so the polling loop is exercised rather than skipped.
    """

    def __init__(self) -> None:
        self.waits = 0

    def wait(self, timeout_ns: int | None = None) -> None:
        self.waits += 1
        time.sleep(0.02)
        return None

    def query_status(self) -> Any:
        return SimpleNamespace(progress=0.0, counters=[SimpleNamespace(name="Materials", current=0, total=6)])


class _NeverSteps:
    """The runtime such an operation belongs to: every step it is asked for is that operation."""

    def __init__(self, operation: Any) -> None:
        self._operation = operation

    def step_async(self, render_products: Any, delta_time: float) -> Any:
        return self._operation


class _Completes:
    """An ovrtx operation that finishes at once, standing in for the ordinary case the budget must not touch."""

    def __init__(self, value: Any) -> None:
        self._value = value
        self.waits = 0

    def wait(self, timeout_ns: int | None = None) -> Any:
        self.waits += 1
        return SimpleNamespace(fetch=lambda timeout_ns=None: self._value)


class _FetchesNothing:
    """An ovrtx operation that has finished and whose *result* never arrives: the vendored ``step``'s second wait."""

    def wait(self, timeout_ns: int | None = None) -> Any:
        return SimpleNamespace(fetch=lambda timeout_ns=None: None)


def test_a_step_inside_its_budget_answers_what_the_vendored_step_answers() -> None:
    """The ordinary case: one wait, one fetch, and nothing recorded as stalled."""
    operation = _Completes("the-products")
    step = ovrtx_renderer._BoundedStep(_NeverSteps(operation), "ovrtx_renderer.log", WRIST_NAME)
    assert step.step({WRIST_PRODUCT}, 1.0 / 60.0) == "the-products"
    assert operation.waits == 1 and step.stalled is None


def test_a_result_that_never_arrives_is_bounded_too() -> None:
    """``step()`` waits twice - for the operation and for its result - and either can be the one that never returns."""
    step = ovrtx_renderer._BoundedStep(
        _NeverSteps(_FetchesNothing()), "ovrtx_renderer.log", WRIST_NAME, budget_s=1.0
    )
    with pytest.raises(ovrtx_renderer._StepStalled) as stalled:
        step.step({WRIST_PRODUCT}, 1.0 / 60.0)
    assert "did not complete in 1 s" in str(stalled.value)
    assert "its status could not be read" in str(stalled.value), "a reply with no status still has to be reported"


def test_a_step_that_never_completes_is_reported_rather_than_waited_on(tmp_path: Path) -> None:
    """The budget, and the two things a reader needs with it: what it was waiting for, and what the runtime said."""
    log = tmp_path / "ovrtx_renderer.log"
    log.write_text("[Info] Logging to file\n[Fatal] [omni.rtx] Out of resource descriptors!\n", encoding="utf-8")
    step = ovrtx_renderer._BoundedStep(_NeverSteps(_NeverCompletes()), str(log), WRIST_NAME, budget_s=1.0)
    with pytest.raises(ovrtx_renderer._StepStalled) as stalled:
        step.step({WRIST_PRODUCT}, 1.0 / 60.0)
    message = str(stalled.value)
    assert WRIST_PRIM in message, "the error does not say which camera stopped"
    assert "did not complete in 1 s" in message, "the error does not say how long it waited"
    assert "Materials = 0/6" in message, "the error does not carry the counters that name the stage it is stuck in"
    assert "Out of resource descriptors" in message, "the error does not carry the runtime's own last fatal line"
    assert step.stalled == message, "the stall is not recorded where the backend can read it"


def test_a_stalled_context_is_not_stepped_again() -> None:
    """The enqueue after a stall is the one call no budget here covers - measured, it does not return either."""
    queued: list[Any] = []

    class _Counting(_NeverSteps):
        def step_async(self, render_products: Any, delta_time: float) -> Any:
            queued.append(render_products)
            return super().step_async(render_products, delta_time)

    step = ovrtx_renderer._BoundedStep(
        _Counting(_NeverCompletes()), "ovrtx_renderer.log", WRIST_NAME, budget_s=1.0
    )
    with pytest.raises(ovrtx_renderer._StepStalled):
        step.step({WRIST_PRODUCT}, 1.0 / 60.0)
    enqueues = len(queued)
    with pytest.raises(ovrtx_renderer._StepStalled) as again:
        step.step({WRIST_PRODUCT}, 1.0 / 60.0)
    assert len(queued) == enqueues, "the stalled context was enqueued to a second time"
    assert str(again.value) == step.stalled, "the second answer does not carry the stall that was recorded"


def test_the_log_may_be_absent_or_clean_and_the_stall_is_still_reported(tmp_path: Path) -> None:
    """A diagnostic must never replace the error it describes: a missing or quiet log is said, not raised."""
    missing = ovrtx_renderer._last_fatal_line(str(tmp_path / "absent.log"))
    quiet = tmp_path / "quiet.log"
    quiet.write_text("[Info] nothing went wrong\n", encoding="utf-8")
    assert "could not be read" in missing, missing
    assert "no fatal line" in ovrtx_renderer._last_fatal_line(str(quiet))


def test_a_stalled_camera_reaches_the_caller_as_an_error(
    front: MultiViewOVRTXRenderer, runtime: _RecordingRuntime
) -> None:
    """The vendored ``render`` logs every ``Exception`` away, so a stall crosses it and becomes the caller's error."""
    wrist = front.create_render_data(_spec(WRIST_REL))
    front.render(wrist)  # loads the context, so the render below is the one that waits
    front._renderer = ovrtx_renderer._BoundedStep(
        _NeverSteps(_NeverCompletes()), "ovrtx_renderer.log", WRIST_NAME, budget_s=1.0
    )
    with pytest.raises(RuntimeError) as raised:
        front.render(wrist)
    assert WRIST_PRIM in str(raised.value) and "did not complete in 1 s" in str(raised.value)
