"""Running a plan: one invocation per step, retried, and what each one did.

:data:`DEFAULT_ATTEMPTS`, :data:`DEFAULT_TIMEOUT_S` and :data:`DEFAULT_RETRY_DELAY_S` are the numbers this half
is written around, and :class:`StepOutcome` records how many attempts a step took, so a transfer that had to be
tried again reads differently from a package that cannot be installed. It is separate from
:mod:`deps.installer` because planning is pure data about a machine's facts while running is the one part that
changes the machine.
"""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from sensetwin.sim.install.installer_process import OutputSink, run_streaming
from sensetwin.sim.install.installer_steps import InstallPlan, InstallStep


#: How long one installer invocation may take [s]. Generous, because a repaired environment may pull a CUDA wheel:
#: measured, the ``+cu132`` torch wheel alone is about 900 MB. ``None`` disables the limit.
DEFAULT_TIMEOUT_S: float | None = 3600.0

#: How many times one invocation is attempted before it is a failure. Three, because the failures this exists for are a
#: dropped connection and a stalled read rather than a package that cannot be installed: measured, the 1,921 MB ``ovrtx``
#: wheel stalled at 1,378 MB and never resumed. Unsatisfiable dependency sets stop on the first failure.
DEFAULT_ATTEMPTS: int = 3

#: How long to wait between attempts [s]. Short enough that three attempts of a large wheel stay inside
#: :data:`DEFAULT_TIMEOUT_S`, long enough that a connection that has just dropped is not asked again immediately.
DEFAULT_RETRY_DELAY_S: float = 15.0

#: The signature a runner has to satisfy. Injectable so that the plan's construction and the outcome's shape are
#: testable without a package manager touching the environment the tests are running in.
Runner = Callable[..., Any]


@dataclass(frozen=True)
class StepOutcome:
    """What one invocation did.

    Attributes:
        step: The step that ran.
        command: The argv that ran.
        returncode: The process's exit status.
        stdout: The tail of its standard output.
        stderr: The tail of its standard error.
        seconds: How long it took, over every attempt.
        attempts: How many attempts it took. ``1`` when it worked first time; more than one is a transfer that had to
            be tried again, which is a different report from a package that cannot be installed.
    """

    step: InstallStep
    command: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    seconds: float = 0.0
    attempts: int = 1

    @property
    def ok(self) -> bool:
        """Returns whether the invocation succeeded."""
        return self.returncode == 0

    def to_dict(self) -> dict[str, Any]:
        """Returns the outcome as JSON-serialisable data.

        Returns:
            The command, the status and the tail of each stream.
        """
        return {
            "dists": list(self.step.dists),
            "command": list(self.command),
            "returncode": self.returncode,
            "seconds": round(self.seconds, 3),
            "attempts": self.attempts,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


@dataclass(frozen=True)
class InstallOutcome:
    """What a whole plan did.

    Attributes:
        plan: The plan that was run.
        steps: One outcome per invocation.
        dry_run: Whether anything was actually executed.
    """

    plan: InstallPlan
    steps: tuple[StepOutcome, ...] = ()
    dry_run: bool = False

    @property
    def ok(self) -> bool:
        """Returns whether every invocation succeeded."""
        return all(outcome.ok for outcome in self.steps)

    @property
    def failed(self) -> tuple[StepOutcome, ...]:
        """Returns the invocations that failed."""
        return tuple(outcome for outcome in self.steps if not outcome.ok)

    def to_dict(self) -> dict[str, Any]:
        """Returns the outcome as JSON-serialisable data.

        Returns:
            The plan, whether it was a dry run, and one entry per invocation.
        """
        return {
            "ok": self.ok,
            "dry_run": self.dry_run,
            "plan": self.plan.to_dict(),
            "steps": [outcome.to_dict() for outcome in self.steps],
        }

    def __str__(self) -> str:
        """Returns a one-line-per-invocation summary, saying when an invocation had to be tried again."""
        if self.dry_run:
            return f"dry run: {len(self.plan.steps)} command(s) not executed"
        if not self.steps:
            return "nothing was installed"
        lines = []
        for outcome in self.steps:
            took = f"{outcome.seconds:.1f}s"
            if outcome.attempts > 1:
                took += f", {outcome.attempts} attempts"
            lines.append(f"{'ok' if outcome.ok else 'FAILED'}  {' '.join(outcome.command)}  ({took})")
        return "\n".join(lines)


def _tail(text: str, *, lines: int = 12) -> str:
    """Returns the last few lines of a stream, so a stored outcome stays readable."""
    plain = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(text or ""))
    parts = [line for line in plain.splitlines() if line.strip()]
    return "\n".join(parts[-lines:])


def _one_attempt(
    run: Runner | None, command: tuple[str, ...], timeout_s: float | None,
    *, on_output: OutputSink | None = None, interactive: bool = False,
) -> tuple[int, str, str]:
    """Runs one attempt and returns its status and its streams, with a timeout and an absent installer as statuses.

    A transfer that stalls, a connection that drops and an executable that is not there all arrive here as something
    other than a return code. None of them is a reason to stop the plan at the first try and none of them is a reason
    to end a tool with a traceback, so each becomes a non-zero status that :func:`run_plan` can retry and report.

    Args:
        run: What runs the command; None uses the built-in runner.
        command: The argv to run.
        timeout_s: How long this attempt may take [s], or ``None`` for as long as it needs.
        on_output: Optional live output callback.
        interactive: Preserve native terminal progress when using the built-in runner.

    Returns:
        ``(returncode, stdout, stderr)``, with ``-1`` for an attempt that never produced a status.
    """
    try:
        if run is None and on_output is not None:
            result = run_streaming(command, timeout=timeout_s, on_output=on_output, interactive=interactive)
        else:
            invoke = run if run is not None else subprocess.run
            result = invoke(list(command), capture_output=True, text=True, timeout=timeout_s, check=False)
            if on_output is not None:
                for name in ("stdout", "stderr"):
                    text = str(getattr(result, name, "") or "")
                    if text:
                        on_output(name, text)
    except subprocess.TimeoutExpired as exc:
        limit = f"{timeout_s:g}s" if timeout_s is not None else "the limit"
        message = f"timed out after {limit} and was killed"
        if on_output is not None:
            on_output("stderr", f"\n[deps] {message}\n")
        stdout, stderr = exc.stdout or "", exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return -1, stdout, f"{stderr}\n{message}"
    except OSError as exc:  # noqa: BLE001 - an installer that cannot be started is a failed step, not a crash
        message = f"{type(exc).__name__}: {exc}"
        if on_output is not None:
            on_output("stderr", f"[deps] {message}\n")
        return -1, "", message
    return (
        int(getattr(result, "returncode", 1)),
        str(getattr(result, "stdout", "") or ""),
        str(getattr(result, "stderr", "") or ""),
    )


def run_plan(
    plan: InstallPlan,
    *,
    dry_run: bool = False,
    timeout_s: float | None = DEFAULT_TIMEOUT_S,
    attempts: int = DEFAULT_ATTEMPTS,
    retry_delay_s: float = DEFAULT_RETRY_DELAY_S,
    runner: Runner | None = None,
    sleeper: Callable[[float], None] | None = None,
    executable: str | None = None,
    uv: str | None = None,
    on_step: Callable[[InstallStep], None] | None = None,
    on_output: OutputSink | None = None,
    interactive: bool = False,
) -> InstallOutcome:
    """Executes a plan, one invocation per step, retrying a step that fails.

    Transfer failures are retried within the configured budget. A resolver that reports unsatisfiable requirements
    stops immediately: repeating its unchanged inputs cannot repair a missing index or a version conflict.

    Args:
        plan: The plan to run.
        dry_run: Print and return without executing anything.
        timeout_s: Per-*attempt* limit [s]. ``None`` waits forever, which is what a very large wheel may need — and
            what a stalled transfer then does, which is why the default is not ``None``.
        attempts: How many times one invocation is attempted before it is a failure. At least one.
        retry_delay_s: How long to wait between attempts [s].
        runner: An optional command runner, injectable for tests. The built-in runner captures output, or streams
            it when on_output is supplied, without changing the outcome format.
        sleeper: How the pause between attempts is taken. Injectable so that a test does not wait.
        executable: The interpreter to invoke. Defaults to the one running the framework.
        uv: The uv to invoke. Defaults to :func:`uv_executable`, resolved per step so that a step after a bootstrap
            step runs the uv that step installed.
        on_step: Called with each step just before its first attempt, for progress on a slow install.
        on_output: Receives a stream name (stdout or stderr) and text for installer output and attempt status.
        interactive: Enable native terminal progress. On Windows, stderr goes directly to the console.

    Returns:
        The outcome, one entry per step, each carrying how many attempts it took. A step that fails every attempt
        stops the plan: later steps were resolved against the environment the earlier ones were meant to fix.
    """
    if dry_run or plan.empty:
        return InstallOutcome(plan=plan, steps=(), dry_run=True)

    sleep = sleeper if sleeper is not None else time.sleep
    allowed = max(1, int(attempts))
    outcomes: list[StepOutcome] = []
    for index, step in enumerate(plan.steps, 1):
        command = step.command(executable=executable, uv=uv)
        if on_step is not None:
            on_step(step)
        started = time.monotonic()
        tries = 0
        status, stdout, stderr = 1, "", ""
        while True:
            tries += 1
            if on_output is not None:
                action = "creating" if step.operation == "venv" else ("removing" if step.operation == "uninstall" else "installing")
                target = step.environment if step.operation == "venv" else ", ".join(step.dists)
                on_output("stderr", f"\n[deps] Step {index}/{len(plan.steps)}: {action} "
                          f"{target} (attempt {tries}/{allowed})\n")
            status, stdout, stderr = _one_attempt(
                runner, command, timeout_s, on_output=on_output, interactive=interactive,
            )
            if on_output is not None:
                message = "completed" if status == 0 else f"failed (exit {status})"
                on_output("stderr", f"\n[deps] Step {index}/{len(plan.steps)} {message}.\n")
            if status == 0 or tries >= allowed:
                break
            diagnostic = (stdout + "\n" + stderr).lower()
            if any(message in diagnostic for message in (
                "no solution found when resolving dependencies", "requirements are unsatisfiable",
            )):
                if on_output is not None:
                    on_output("stderr", "[deps] Dependency resolution failed; unchanged requirements are not retried.\n")
                break
            if on_output is not None:
                on_output("stderr", f"[deps] Retrying in {retry_delay_s:g}s.\n")
            sleep(retry_delay_s)
        outcomes.append(
            StepOutcome(
                step=step,
                command=command,
                returncode=status,
                stdout=_tail(stdout),
                stderr=_tail(stderr),
                seconds=time.monotonic() - started,
                attempts=tries,
            )
        )
        if not outcomes[-1].ok:
            break
    return InstallOutcome(plan=plan, steps=tuple(outcomes), dry_run=False)


def summary_lines(outcome: InstallOutcome, report_before: Any = None, report_after: Any = None) -> Sequence[str]:
    """Returns the lines a CLI prints around an install, so the tool and the library say the same thing.

    Args:
        outcome: What was run.
        report_before: The verification report from before, when there was one.
        report_after: The verification report from after, when there was one.

    Returns:
        The lines, in reading order.
    """
    lines: list[str] = []
    if report_before is not None and not report_before.ok:
        lines.append(f"before: {len(report_before.failures)} failure(s), {len(report_before.warnings)} warning(s)")
    lines.append(str(outcome))
    if report_after is not None:
        lines.append(f"after: {len(report_after.failures)} failure(s), {len(report_after.warnings)} warning(s)")
    return tuple(lines)
