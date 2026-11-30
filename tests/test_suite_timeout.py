"""The suite bounds every test, because a test here can otherwise never return.

`pytest.ini` is the suite's runner and this is the scan that keeps its bound on. The bound is not tidiness. A camera of
the RTX path is routed by `deps/ovrtx_renderer.py` to the vendored `isaaclab_ov` backend, and that backend renders
through ovrtx's **synchronous** `step()`: `step()` is `step_async().wait().fetch()` with `wait()` called without a
timeout, which `ovrtx/_src/renderer.py` maps to `OVRTX_TIMEOUT_INFINITE` - 0xFFFFFFFFFFFFFFFF ns. An operation that
never signals therefore parks the worker with no error and no end, and the bounded call the same library offers
(`wait(timeout_ns=...)`, `0` to poll for readiness) is the one thing that call site does not use.

Measured on this box before the bound existed: a 2-worker `python -m pytest tests -q` sat at **97 %** for 20 minutes
with one worker at **1308 s** of CPU, **8.1 GB** RSS and the GPU at **97 %**, its main thread in
`ovrtx/_src/bindings.py:1145 wait_op` under `tests/integration/test_renderer_backends.py`. That stack is the whole
reason the bound is worth having: it is the only artefact that named the deadlock, and it was produced by a timeout
rather than by the run ending on its own.

There are five statements to keep and each is a test below, because an ini key is read by nobody once the thing it
configures is gone: no `timeout` at all; a `timeout` whose plugin is not installed, which `required_plugins` is what
turns into a refusal to start rather than a silent no-op; a `timeout_method` that cannot interrupt the call it exists
for - a signal handler runs only when the main thread reaches a bytecode boundary, so it cannot stop a *native* call,
where `thread` dumps every thread's stack and calls `os._exit(1)`; no `faulthandler_timeout`, which is the difference
between the hang being *named* and the worker dying anonymously; and a bound so far above every test it bounds that a
stopped worker outlasts the patience of whoever is waiting for the suite rather than the bound. The fourth is measured
rather than argued: bounded by `timeout` alone, a run ended with `[gw1] node down: Not properly terminated` and no stack
in the log, and with `faulthandler_timeout` set the same log carried the `wait_op` frames. The fifth is measured too -
the bound was **600** s, and the stall below held a worker for the ten minutes that allowed. `docs/01-dependencies` §9
states the same set. `docs/01-dependencies` §11 is the rendering path all of it is about.
"""

from __future__ import annotations

import configparser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PYTEST_INI = ROOT / "pytest.ini"
"""The suite's runner, and the one file all of these are read from."""

PLUGIN = "pytest-timeout"
"""The distribution that reads every key below. `required_plugins` has to name it by exactly this name."""

SLOWEST_MEASURED_S = 200.17
"""The slowest single test this suite has measured [s]: `tests/integration/test_tactile_pad.py::test_the_proxy_coupling_resolves_the_coupled_ones_own_close`, one process, this box.

One process rather than two, and the slower of the two readings is the one to state: with two workers sharing one GPU a
test is longer than it is alone, so this is the *floor* the bound is stated against and not the duration the bound has
to survive. **200.17 s is the tier's own attachment's**, which is the anchored glue; the same case at the pin is
**174.63 s**, and the 77.46 s this originally named was `tests/tools/test_run_task_flags.py`, which is not the slowest
test here at either attachment - a bound stated against it was 1.2x the real one and failed this case under contention.
"""

RATIO_CEILING = 4.0
"""How far above the slowest measured test the bound may sit [-].

The bound exists to end a test that has *stopped*, so a bound that a stopped test outlasts is the failure it was meant
to catch. `pytest.ini` states the same number as a margin rather than a round figure: **420** s is 2.1x
:data:`SLOWEST_MEASURED_S`, where the 600 s bound this started as was 3.0x and held a stuck worker for ten minutes.
"""

METHOD = "thread"
"""The one method that stops a hang inside a native call, because it exits the process instead of raising."""


def _suite() -> configparser.SectionProxy:
    """Returns `pytest.ini`'s `[pytest]` section.

    Returns:
        The section, as `configparser` read it.
    """
    parser = configparser.ConfigParser()
    read = parser.read(PYTEST_INI, encoding="utf-8")
    assert read, f"{PYTEST_INI} could not be read"
    assert parser.has_section("pytest"), f"{PYTEST_INI} states no [pytest] section"
    return parser["pytest"]


def test_the_suite_states_a_timeout_above_every_test_it_has_measured() -> None:
    """A finite bound, and one that no legitimate test of this suite can reach."""
    raw = _suite().get("timeout", "").strip()
    assert raw, "pytest.ini states no `timeout`, so a test that never returns hangs the suite instead of failing"
    limit = float(raw)
    assert limit > SLOWEST_MEASURED_S, (
        f"the suite's bound is {limit} s, at or below the slowest test it has measured ({SLOWEST_MEASURED_S} s), so it "
        "would fail a test that is merely slow rather than one that had stopped"
    )


def test_the_timeout_method_is_the_one_that_exits_a_native_call() -> None:
    """`thread`, because a signal cannot be handled while the main thread is inside the call that hangs."""
    method = _suite().get("timeout_method", "").strip()
    assert method == METHOD, (
        f"pytest.ini states `timeout_method = {method or '(nothing)'}`, and only `{METHOD}` stops a hang that is inside "
        "a native call: it dumps every thread's stack and calls os._exit(1), where a signal handler waits for the main "
        "thread to reach a bytecode boundary it will never reach"
    )


def test_the_stack_is_dumped_before_the_worker_is_killed() -> None:
    """`faulthandler_timeout` below the bound, because the kill is what loses the stack that names the hang."""
    raw = _suite().get("faulthandler_timeout", "").strip()
    assert raw, (
        "pytest.ini states no `faulthandler_timeout`, so a timed-out worker dies as 'node down: Not properly "
        "terminated' with no stack at all: `thread` exits with os._exit(1), which skips the flush of the dump it writes "
        "through the terminal writer, where faulthandler writes to the raw file descriptor and survives"
    )
    dump_at = float(raw)
    limit = float(_suite().get("timeout", "0").strip() or 0.0)
    assert 0.0 < dump_at < limit, (
        f"the suite dumps stacks at {dump_at} s and kills the worker at {limit} s, so the stack arrives only when the "
        "dump comes first"
    )


def test_the_plugin_that_reads_the_timeout_is_required() -> None:
    """`required_plugins` names it, so a machine without it refuses to start rather than unbinding every test."""
    required = _suite().get("required_plugins", "")
    assert PLUGIN in required, (
        f"pytest.ini's `required_plugins` does not name {PLUGIN}, so on a machine without it the `timeout` key is read "
        "by nobody and the suite hangs again with nothing to say that a bound was ever meant to be there"
    )


def test_the_bound_is_near_enough_to_the_tests_it_bounds_to_be_reached() -> None:
    """A bound a stopped test can outlast is the failure it was meant to catch, one worker at a time."""
    limit = float(_suite().get("timeout", "0").strip() or 0.0)
    ceiling = RATIO_CEILING * SLOWEST_MEASURED_S
    assert 0.0 < limit <= ceiling, (
        f"the suite's bound is {limit} s, past {RATIO_CEILING}x the slowest test it has measured "
        f"({SLOWEST_MEASURED_S} s, so past {ceiling:.2f} s), so a test that has stopped rather than one that is slow "
        "holds the suite for that long before the bound is reached at all"
    )
