"""The suite's own end-of-run report: which failure in a worker started the chain the rest of that worker followed.

**A worker is one process with one device**, and one live simulation per process is this stack's rule (`pytest.ini`). That
is what makes a red run hard to read: a scene build that dies leaves the device, the USD stage and the warp capture in
whatever state it died in, so every test *after it in that process* fails too — and a run of 43 failures and errors is
usually one failure and 42 of its consequences. Measured on this box: `tests/integration/test_vase_render.py` passes **5
of 5** in **20.74 s** alone and errors **5 of 5** in **4.92 s** when a scene build has already failed in its process,
dying on `A prim already exists at path`. `pytest.ini` states the same history from the runner's side.

**This report is positional and says so.** It does not diagnose: it names, per process, the **first** test that failed
and what followed it, and it says in as many words that the order is the evidence. A test that failed is not thereby
guilty of the next one's failure — a process that has already failed is not a clean measurement of anything after it,
which is exactly why the count on its own tells a reader nothing and the order tells them where to start. And the first
failure *reported* is the one it names, which is not necessarily the first damage: a test that broke its process and
still passed is invisible here, and the report says that too.

**What it is worth is the first line of each block**, and the three shapes it separates: a process that never failed is
part of the answer — the damage of a red run in this suite lands in one worker and leaves the other clean — a process
with one failure has nothing to blame, and a process with thirteen has one test to read and twelve to ignore. Printed
only when some process followed a failure, so a green run and a run of independent single failures say nothing new.

**A `conftest` and not a plugin package**, because the suite has one runner (`pytest.ini`) and this is two hooks on it:
`pytest_runtest_logreport` collects, `pytest_terminal_summary` prints. Under `pytest-xdist` the controller calls both and
each report carries its own worker's id; in a worker or under `-n 0` there is one process and the id is its pid.
`tests/test_failure_chain.py` renders the summary from built failures and pins the words.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any, Iterable

__all__ = ["Chains", "Failure", "Process", "failure_chains", "pytest_runtest_logreport", "pytest_terminal_summary"]

MESSAGE_CHARS: int = 92
"""How much of a failure's own message the report keeps [chars].

A message is the second thing a reader needs — *what* went wrong, beside *where* it started — and a full traceback in a
summary is how a run's output stops being readable. The first line of a pytest message is the exception's own, which is
the whole of it for the failures this is for; the rest is truncated rather than dropped silently, with the ellipsis
marking it.
"""

SITE_PARTS: int = 2
"""How many trailing path components of the crash site the report prints [-] — the file and the line's own module.

The full path is a site-packages path on this box, several of which are long and none of which distinguishes one failure
from another; the file's stem and its parent directory do.
"""


@dataclasses.dataclass(frozen=True, slots=True)
class Failure:
    """One test that failed or errored in one process, as the summary states it.

    Attributes:
        nodeid: The test, as pytest names it [-].
        when: Which of the three phases failed — ``setup``, ``call`` or ``teardown`` [-].
        message: The failure's own one-line message, truncated to :data:`MESSAGE_CHARS` [-].
        site: Where it was raised, ``file.py:line`` [-], or an empty string when the report carried none.
    """

    nodeid: str
    when: str
    message: str
    site: str

    def stated(self) -> str:
        """Returns this failure as one line: its message, and its site when it has one."""
        return f"{self.message}  ({self.site})" if self.site else self.message


@dataclasses.dataclass(slots=True)
class Process:
    """One worker's failures, in the order that worker ran them.

    Attributes:
        name: How the report names the process [-]: ``gw0`` under xdist, or ``pid 12345``.
        failures: What failed in it, first-failed first [-].
    """

    name: str
    failures: list[Failure] = dataclasses.field(default_factory=list)

    @property
    def cause(self) -> Failure:
        """Returns the first failure of this process, which is what everything after it follows [-].

        Not a diagnosis and named for the report rather than for the code: a process that has failed is a process whose
        later tests are not a clean measurement, and this is the failure that made it one.
        """
        return self.failures[0]

    @property
    def after(self) -> list[Failure]:
        """Returns the failures that followed :attr:`cause` in this process [-], which may be none of them."""
        return self.failures[1:]


def _tail(path: str | None) -> str:
    """Returns the last :data:`SITE_PARTS` components of a path [-], or an empty string for none."""
    if not path:
        return ""
    parts = str(path).replace("\\", "/").rstrip("/").split("/")
    return "/".join(parts[-SITE_PARTS:])


def _collapse(text: str) -> str:
    """Returns a message on one line, truncated to :data:`MESSAGE_CHARS` [-].

    Whitespace is collapsed because a pytest message can carry a newline and an indent, and a summary line that wraps is
    a summary line a reader has to reassemble.
    """
    single = " ".join(str(text).split())
    return single if len(single) <= MESSAGE_CHARS else single[: MESSAGE_CHARS - 3] + "..."


def failure(report: Any) -> Failure:
    """Returns the :class:`Failure` a pytest report states, which is its message and where it was raised.

    Two shapes are read because pytest writes two: an exception report carries a ``reprcrash`` with the message and the
    site, and a report that is not one — a worker xdist found dead, a collection error — carries text and no site.
    """
    longrepr = report.longrepr
    crash = getattr(longrepr, "reprcrash", None)
    if crash is not None:
        return Failure(
            nodeid=report.nodeid,
            when=report.when,
            message=_collapse(crash.message),
            site=f"{_tail(crash.path)}:{crash.lineno}",
        )
    lines = [line for line in str(longrepr).splitlines() if line.strip()]
    return Failure(nodeid=report.nodeid, when=report.when, message=_collapse(lines[-1] if lines else ""), site="")


class Chains:
    """The failures of one run, grouped by the process that ran them and kept in the order it ran them.

    Fed by :func:`pytest_runtest_logreport`, read once by :func:`pytest_terminal_summary`; a class rather than a list so
    that a test can build one from reports it made up (`tests/test_failure_chain.py`).
    """

    def __init__(self) -> None:
        """Builds an empty collection."""
        self.processes: dict[str, Process] = {}
        """The processes seen so far, keyed by the name :meth:`name` gives their reports [-], in first-report order."""

    @staticmethod
    def name(report: Any) -> str:
        """Returns which process a report came from [-], which is what a chain is a chain *within*.

        xdist stamps the worker's id on every report it relays, so that is read first; a report xdist built itself — the
        one it writes when a worker died — carries the worker on the report's own ``node`` instead; and a report with
        neither came from this process, which happens under ``-n 0`` and on the worker's side of a distributed run.
        """
        worker = getattr(report, "worker_id", None) or getattr(getattr(report, "node", None), "id", None)
        return str(worker) if worker else f"pid {os.getpid()}"

    def add(self, report: Any) -> None:
        """Records one report, keeping the process it came from whether or not the test in it failed.

        **A process with no failures is as much a part of the answer as one with forty.** The failures of a red run in
        this suite land in one worker and leave the other clean, which is the difference between a poisoned process and
        a broken repository — so every report names its process, and only a failing one is counted against it.

        **A test is one failure however many reports it writes.** A fixture that fails in ``setup`` gives a report for
        the setup and a second for the teardown that unwinds it, and a test's teardown can fail after its call did; the
        first report is the one that says what happened, so the later ones are dropped rather than counted twice.
        """
        name = self.name(report)
        process = self.processes.get(name)
        if process is None:
            process = self.processes[name] = Process(name=name)
        if not getattr(report, "failed", False):
            return
        if any(recorded.nodeid == report.nodeid for recorded in process.failures):
            return
        process.failures.append(failure(report))

    def lines(self) -> list[str]:
        """Returns the report as its lines [-], or nothing at all when no process followed a failure."""
        return failure_chains(self.processes.values())


def _kinds(failures: Iterable[Failure]) -> list[tuple[Failure, list[Failure]]]:
    """Returns failures grouped by their own message and site, in first-seen order [-].

    What a chain looks like from a distance is a handful of distinct reasons repeated: twelve tests that all died on one
    `A prim already exists at path` are one fact about the process, and printing them as twelve lines hides it.
    """
    groups: list[tuple[Failure, list[Failure]]] = []
    for item in failures:
        for key, group in groups:
            if (key.message, key.site) == (item.message, item.site):
                group.append(item)
                break
        else:
            groups.append((item, [item]))
    return groups


def failure_chains(processes: Iterable[Process]) -> list[str]:
    """Returns the report's lines for a run's processes [-], which is nothing for a run that followed no failure.

    A process states its **cause** — the first test that failed there — and then, in one line per distinct reason, what
    followed it. A process whose single failure nothing followed is stated as such, and a process that never failed is
    stated too, because which failures are *not* part of a chain — and which process is not part of the damage at all —
    is half of what a reader is trying to work out.
    """
    seen = list(processes)
    chained = [process for process in seen if len(process.failures) > 1]
    if not chained:
        return []
    lines = [
        "This suite runs one process per worker, so a test that fails can leave the tests after it in that process",
        "failing for a reason of its own. Each worker below is listed in the order it ran: the first failure is where",
        "its chain starts and the rest follow it. That order is the evidence and not a diagnosis - nothing here says a",
        "test after a failure was caused by it, only that it cannot be read as though the process were clean. The first",
        "failure *reported* is what starts a chain, and a test that damaged its process and passed is invisible to this.",
        "",
    ]
    for process in seen:
        count = len(process.failures)
        if count == 0:
            lines.append(f"[{process.name}] no failure")
            continue
        if count == 1:
            lines.append(f"[{process.name}] 1 failed or errored, and nothing followed it in that process")
            lines.append(f"  {process.cause.nodeid}")
            lines.append(f"  {process.cause.stated()}")
            lines.append("")
            continue
        lines.append(
            f"[{process.name}] {count} failed or errored: 1 cause, then {count - 1} after it in that process"
        )
        lines.append(f"  cause  {process.cause.nodeid}")
        lines.append(f"         {process.cause.when}: {process.cause.stated()}")
        kinds = _kinds(process.after)
        lines.append(f"  after  {count - 1} in {len(kinds)} kind{'s' if len(kinds) != 1 else ''} of failure:")
        for _, group in kinds:
            lines.append(f"    {len(group):4d}x  {group[0].stated()}")
            lines.append(f"           first: {group[0].nodeid}")
        lines.append("")
    return lines


_CHAINS = Chains()
"""The run's failures, which the two hooks below are the two halves of [-]: filled per report, read once at the end."""


def pytest_runtest_logreport(report: Any) -> None:
    """Records every failing report, which :func:`failure_chains` then orders per process."""
    _CHAINS.add(report)


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: Any) -> None:
    """Prints the chains, in a process that can see the whole run and only there.

    A worker's own summary would be its own failures with no report to compare them to — and its output is relayed by
    the controller anyway, so printing there would state each worker's half twice. ``workerinput`` is what xdist sets on
    a worker's config and never on the controller's.

    **It lands under the tracebacks and above pytest's short summary**, which is the terminal reporter's own doing and
    not an ordering this asks for: it prints the failures *before* calling this hook and the short summary after every
    implementation has returned (`_pytest.terminal`). So a reader meets the cause on the way to the list of what
    followed it, which is the order the two are useful in.
    """
    if getattr(config, "workerinput", None) is not None:
        return
    lines = _CHAINS.lines()
    if not lines:
        return
    terminalreporter.write_sep("=", "failure chains")
    for line in lines:
        terminalreporter.write_line(line)
