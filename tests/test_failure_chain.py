"""The suite's end-of-run report: the first failure of each worker, and what followed it there.

`conftest.py` states the design and the numbers; this file pins the words and the two hooks. It is a scan of one
behaviour — how a run's failures are grouped into chains — so it lives here rather than in a module's directory, and it
loads the repository's `conftest` **by path** because a conftest is not an importable module: it is a file pytest loads
under a name of its own per directory (`tests/deps/test_newton_capture.py` reads a probe the same way).

Nothing here is a claim about a real red run's *content*: the failures are built, so the cases are about the report and
not about what this box happens to do. `docs/01-dependencies` §13 is where the report and the two measured red runs it
was written from are stated.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _suite_conftest() -> Any:
    """Returns the repository's `conftest` as a module, which is where the report lives [-].

    Loaded by path because a conftest is not an importable module: pytest loads this file itself, under a name of its
    own, and there is nothing to `import`. It is registered in `sys.modules` for the length of the load and taken out
    again after: a `@dataclass(slots=True)` class is built by looking its own module up there, and `dataclasses` raises
    `AttributeError: 'NoneType' object has no attribute '__dict__'` without it — measured, and the report this file is
    about printed that eight times before the file was finished.
    """
    import sys

    name = "_suite_conftest_under_test"
    spec = importlib.util.spec_from_file_location(name, ROOT / "conftest.py")
    assert spec is not None and spec.loader is not None, "the repository's conftest.py is not loadable"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    return module


class _Crash:
    """A pytest `ReprCrash`, which is where a report states its message and the site it was raised at [-].

    The path is written the way this box writes one — a deep `site-packages` path with backslashes — because what the
    report does with it is the thing under test.
    """

    def __init__(self, message: str, path: str, lineno: int) -> None:
        """States a crash site."""
        self.message = message
        self.path = path
        self.lineno = lineno


class _LongRepr:
    """A pytest `ExceptionInfo`, which is a crash a report carries."""

    def __init__(self, crash: _Crash | None = None, text: str = "") -> None:
        """States either a crash or plain text, the two shapes a report comes in."""
        self.reprcrash = crash
        self._text = text

    def __str__(self) -> str:
        """Returns the text a report with no crash states."""
        return self._text


class _Report:
    """A pytest report, as the collector reads one: a nodeid, a phase, an outcome and a long representation."""

    def __init__(
        self,
        nodeid: str,
        *,
        when: str = "call",
        failed: bool = True,
        longrepr: Any = None,
        worker_id: str | None = "gw0",
        node_id: str | None = None,
    ) -> None:
        """States one report."""
        self.nodeid = nodeid
        self.when = when
        self.failed = failed
        self.longrepr = _LongRepr() if longrepr is None else longrepr
        if worker_id is not None:
            self.worker_id = worker_id
        if node_id is not None:
            self.node = type("_Node", (), {"id": node_id})()


def _failed(nodeid: str, message: str, *, when: str = "call", worker_id: str = "gw0") -> _Report:
    """Returns a report of a test that failed with the given message."""
    return _Report(
        nodeid,
        when=when,
        longrepr=_LongRepr(_Crash(message, "C:\\env\\Lib\\site-packages\\newton\\_src\\geometry\\narrow_phase.py", 1187)),
        worker_id=worker_id,
    )


def test_a_run_that_followed_no_failure_says_nothing() -> None:
    """The one thing this report must not do is add lines to a run whose failures are independent."""
    conftest = _suite_conftest()
    chains = conftest.Chains()
    chains.add(_failed("tests/integration/test_a.py::test_one", "AssertionError: 1 != 2"))
    assert chains.lines() == [], "a single failure started no chain, so there is nothing to report about it"


def test_the_cause_is_named_and_what_followed_it_is_counted_and_grouped() -> None:
    """**The demand this exists for**: which failure in a worker started the chain, and what the rest of it was.

    Twelve tests that all died on one prim that already exists are one fact about the process and not twelve tests; the
    report has to say so, and it has to put the test that *started* the process failing before them.
    """
    conftest = _suite_conftest()
    chains = conftest.Chains()
    cause = "tests/integration/test_appearance_mesh_cup.py::test_the_cup_is_grasped"
    chains.add(_failed(cause, "Warp CUDA error 901 in narrow_phase.launch_custom_write"))
    for index in range(5):
        chains.add(_failed(f"tests/integration/test_vase_render.py::test_vase_{index}", "A prim already exists"))
    for index in range(7):
        chains.add(_failed(f"tests/hardware/test_tactile_pad.py::test_pad_{index}", "RuntimeError: the device is lost"))
    lines = chains.lines()
    assert lines, "one cause and twelve after it is exactly what this report is for"
    text = "\n".join(lines)
    assert cause in text, "the first failure of the process is what a reader has to start at"
    assert "1 cause, then 12 after it" in text, f"the shape of the chain is not stated:\n{text}"
    assert "   5x  A prim already exists  (geometry/narrow_phase.py:1187)" in text, (
        f"five failures with one message are one line and not five:\n{text}"
    )
    assert "   7x  RuntimeError: the device is lost" in text, f"the second kind is missing:\n{text}"
    assert text.index(cause) < text.index("test_vase_0"), "the cause is printed before what followed it"
    assert "first: tests/integration/test_vase_render.py::test_vase_0" in text, (
        f"a kind of failure names the first test that hit it:\n{text}"
    )


def test_a_process_whose_single_failure_nothing_followed_is_told_apart() -> None:
    """Which failures are *not* part of a chain is half of what a reader is working out."""
    conftest = _suite_conftest()
    chains = conftest.Chains()
    chains.add(_failed("tests/integration/test_cup.py::test_one", "Warp CUDA error 901"))
    chains.add(_failed("tests/integration/test_cup.py::test_two", "RuntimeError: A prim already exists"))
    chains.add(_failed("tests/hardware/test_gel.py::test_three", "AssertionError: 0.1 != 0.2", worker_id="gw1"))
    text = "\n".join(chains.lines())
    assert "[gw0] 2 failed or errored: 1 cause, then 1 after it in that process" in text, (
        f"the worker that followed a failure is the block the reader has to start at:\n{text}"
    )
    assert "[gw1] 1 failed or errored, and nothing followed it in that process" in text, (
        f"a worker with one failure is not a chain and has to be stated as one failure:\n{text}"
    )
    assert text.index("test_cup.py::test_one") < text.index("test_gel.py::test_three"), (
        "the worker whose process failed is printed before the one whose did not"
    )


def test_a_process_that_never_failed_is_named_and_not_left_out() -> None:
    """**The worker this is really about is the clean one.** The two above differ in degree; a run that failed *only* in
    `gw0` is a poisoned process, and one that failed in both is a repository that is broken — the reader cannot tell
    those apart from a list of failures, and this line is what tells them."""
    conftest = _suite_conftest()
    chains = conftest.Chains()
    chains.add(_failed("tests/integration/test_cup.py::test_one", "Warp CUDA error 901"))
    chains.add(_failed("tests/integration/test_cup.py::test_two", "RuntimeError: A prim already exists"))
    chains.add(_Report("tests/hardware/test_gel.py::test_three", failed=False, worker_id="gw1"))
    lines = chains.lines()
    assert "[gw1] no failure" in lines, f"the process that was not damaged is part of the answer:\n{lines}"
    assert lines.index("[gw1] no failure") > lines.index(
        "[gw0] 2 failed or errored: 1 cause, then 1 after it in that process"
    ), "the damaged process is the one a reader is sent to first"


def test_a_test_that_reports_twice_is_one_failure() -> None:
    """A fixture that fails in setup writes a second report when its teardown unwinds, and it is not a second failure."""
    conftest = _suite_conftest()
    chains = conftest.Chains()
    nodeid = "tests/integration/test_cup.py::test_the_scene_builds"
    chains.add(_failed(nodeid, "RuntimeError: the scene did not build", when="setup"))
    chains.add(_failed(nodeid, "RuntimeError: the scene did not build", when="teardown"))
    chains.add(_failed("tests/integration/test_cup.py::test_the_next_one", "RuntimeError: A prim already exists"))
    lines = chains.lines()
    assert "1 cause, then 1 after it" in "\n".join(lines), f"a test is one failure, not one per phase:\n{lines}"


def test_a_failure_is_read_from_a_crash_site_and_a_dead_worker() -> None:
    """Two shapes of report: an exception with a site, and xdist's text for a worker that never returned."""
    conftest = _suite_conftest()
    crashed = conftest.failure(_failed("tests/a.py::test_one", "ValueError: nope"))
    assert crashed.message == "ValueError: nope"
    assert crashed.site == "geometry/narrow_phase.py:1187", f"the site is the file and not the whole path: {crashed.site}"
    dead = conftest.failure(
        _Report("tests/b.py::test_two", longrepr=_LongRepr(text="\n  worker gw0 crashed\n  Not properly terminated\n"))
    )
    assert dead.message == "Not properly terminated" and dead.site == "", (
        f"a report with no crash states its last line and no site: {dead}"
    )


def test_the_worker_that_died_is_the_process_its_failures_are_grouped_under() -> None:
    """xdist's own report for a dead worker carries the worker on the report and not in a `worker_id`."""
    conftest = _suite_conftest()
    chains = conftest.Chains()
    chains.add(_failed("tests/a.py::test_one", "Warp CUDA error 901", worker_id="gw0"))
    chains.add(_Report("tests/a.py::test_two", worker_id=None, node_id="gw0", longrepr=_LongRepr(text="Not terminated")))
    assert list(chains.processes) == ["gw0"], "the two reports came from one process and are one chain"


def test_the_summary_prints_the_chains_and_nothing_in_a_worker() -> None:
    """The two hooks are the report: one collects and one prints, and only the process that sees the whole run prints."""
    conftest = _suite_conftest()

    class _Terminal:
        """A terminal reporter, keeping what the summary wrote."""

        def __init__(self) -> None:
            self.separators: list[tuple[str, str]] = []
            self.lines: list[str] = []

        def write_sep(self, sep: str, title: str) -> None:
            """Keeps a separator."""
            self.separators.append((sep, title))

        def write_line(self, line: str) -> None:
            """Keeps a line."""
            self.lines.append(line)

    chains = conftest.Chains()
    chains.add(_failed("tests/a.py::test_one", "Warp CUDA error 901"))
    chains.add(_failed("tests/a.py::test_two", "A prim already exists"))
    conftest._CHAINS = chains
    controller = _Terminal()
    conftest.pytest_terminal_summary(controller, 1, type("_Config", (), {})())
    assert controller.separators == [("=", "failure chains")], "the report is a section of its own"
    assert any("tests/a.py::test_one" in line for line in controller.lines), "the cause reached the terminal"
    worker = _Terminal()
    conftest.pytest_terminal_summary(worker, 1, type("_Config", (), {"workerinput": {}})())
    assert worker.separators == [] and worker.lines == [], (
        "a worker relays its output to the controller, so its own summary would state the same failures twice"
    )


def test_the_report_is_ascii() -> None:
    """This box's console is cp1252, and a report that cannot be written is a report a reader does not get."""
    conftest = _suite_conftest()
    chains = conftest.Chains()
    chains.add(_failed("tests/a.py::test_one", "Warp CUDA error 901"))
    chains.add(_failed("tests/a.py::test_two", "A prim already exists"))
    for line in chains.lines():
        line.encode("ascii")
