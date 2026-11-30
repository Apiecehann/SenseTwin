"""Running a plan: the dry run that reaches no runner, the argv a runner is handed, and the attempts it gets.

A plan is pure data until `run_plan` is called with one, and every case here is about that seam - that a dry run never
reaches the runner, that a failing step stops the ones resolved against the environment it was meant to fix, that a
stored outcome keeps the tail of each stream, and that a dropped connection is tried again rather than reported. The
plan is `test_installer.py` and the installer it runs is `test_installer_uv.py`.
"""

from __future__ import annotations

import subprocess

from deps.facts import RuntimeFacts
from deps.installer import (
    DEFAULT_ATTEMPTS,
    DEFAULT_RETRY_DELAY_S,
    InstallOutcome,
    InstallPlan,
    install,
    run_plan,
)

from _installer_scene import FakeRunner, _absent, _plan, facts


def _never_called(argv: object, **kwargs: object) -> object:
    """A runner that fails the test if anything ever reaches it."""
    raise AssertionError("a plan was executed when the test said nothing should be")


def test_a_dry_run_reaches_no_runner(facts: RuntimeFacts) -> None:
    """`--plan` and `--dry-run` have to be safe on a machine where nothing may be changed."""
    plan = _plan(_absent(facts, "torch", "h5py"))
    outcome = run_plan(plan, dry_run=True, runner=_never_called)
    assert outcome.dry_run and outcome.steps == ()
    assert "dry run" in str(outcome)
    assert outcome.ok


def test_the_runner_receives_the_argv_and_a_failure_stops_the_plan(facts: RuntimeFacts) -> None:
    """A failing step stops the run: the later steps were resolved against the environment it was meant to fix."""
    plan = _plan(_absent(facts, "h5py"), upgrade=False)
    assert len(plan.steps) == 1
    runner = FakeRunner(1, stdout="ERROR: no matching distribution", stderr="boom")
    outcome = run_plan(plan, runner=runner, attempts=1)
    assert outcome.ok is False
    assert len(outcome.failed) == 1
    assert outcome.steps[0].attempts == 1
    assert runner.calls[0][0] == list(plan.steps[0].command())
    assert runner.calls[0][1]["check"] is False, "the installer reads the status rather than raising on it"

    two = InstallPlan(
        steps=(plan.steps[0], plan.steps[0]), upgrade=False, checked=1
    )
    stopping = FakeRunner(1)
    run_plan(two, runner=stopping, attempts=1)
    assert len(stopping.calls) == 1, "the second step never ran"


def test_the_outcome_keeps_the_tail_of_each_stream(facts: RuntimeFacts) -> None:
    """A stored outcome is read by a person later, and the first line of an install log is the least interesting one."""
    plan = _plan(_absent(facts, "h5py"))
    long_output = "\n".join(f"line {index}" for index in range(40))
    outcome = run_plan(plan, runner=FakeRunner(0, stdout=long_output, stderr="note"))
    stored = outcome.steps[0]
    assert stored.ok and stored.returncode == 0
    assert "line 39" in stored.stdout and "line 0" not in stored.stdout
    assert stored.seconds >= 0.0
    assert outcome.to_dict()["steps"][0]["stderr"] == "note"


def test_install_with_a_fake_runner_never_touches_this_environment(facts: RuntimeFacts) -> None:
    """The whole seam, exercised end to end with the only call that could change a machine replaced."""
    runner = FakeRunner(0, stdout="Successfully installed h5py")
    plan, outcome = install(_absent(facts, "h5py"), runner=runner, uv="uv")
    assert plan.dists == ("h5py",)
    assert outcome.ok and not outcome.dry_run
    assert len(runner.calls) == 1
    assert outcome.to_dict()["plan"]["dists"] == ["h5py"]
    assert isinstance(outcome, InstallOutcome) and isinstance(plan, InstallPlan)


def test_a_step_that_fails_is_attempted_again_and_the_outcome_says_how_many_times(facts: RuntimeFacts) -> None:
    """The failures this meets are dropped connections and stalled reads, which a second attempt usually survives."""
    plan = _plan(_absent(facts, "h5py"), upgrade=False)
    waits: list[float] = []
    runner = FakeRunner(1, 1, 0, stdout="Successfully installed h5py")
    outcome = run_plan(plan, runner=runner, sleeper=waits.append)
    assert outcome.ok, str(outcome)
    assert outcome.steps[0].attempts == 3, "two failures and then the one that worked"
    assert len(runner.calls) == 3
    assert waits == [DEFAULT_RETRY_DELAY_S, DEFAULT_RETRY_DELAY_S], "and it waited between them"
    assert "3 attempts" in str(outcome), "a reader has to tell 'took three goes' from 'cannot be installed'"


def test_a_step_that_fails_every_attempt_reports_the_last_one(facts: RuntimeFacts) -> None:
    """Three tries is the whole budget: what is reported is the last attempt's."""
    plan = _plan(_absent(facts, "h5py"), upgrade=False)
    runner = FakeRunner(1, 1, 1, stderr="ERROR: no matching distribution")
    outcome = run_plan(plan, runner=runner, sleeper=lambda _: None)
    assert not outcome.ok and outcome.steps[0].attempts == DEFAULT_ATTEMPTS
    assert len(runner.calls) == 3
    assert "no matching distribution" in outcome.steps[0].stderr


def test_attempts_of_one_is_one_try_and_no_wait(facts: RuntimeFacts) -> None:
    """A caller that would rather fail fast says so, and the pause is not taken for an attempt that will not happen."""
    plan = _plan(_absent(facts, "h5py"), upgrade=False)
    waits: list[float] = []
    runner = FakeRunner(1, 1, 1)
    outcome = run_plan(plan, runner=runner, attempts=1, sleeper=waits.append)
    assert not outcome.ok and len(runner.calls) == 1 and waits == []


def test_a_stalled_transfer_is_a_failed_attempt_rather_than_a_traceback(facts: RuntimeFacts) -> None:
    """Measured: the 1,921 MB ``ovrtx`` wheel stalled at 1,378 MB, and ``subprocess.run`` raises rather than returns."""
    plan = _plan(_absent(facts, "h5py"), upgrade=False)

    def stalled(argv: object, **kwargs: object) -> object:
        raise subprocess.TimeoutExpired(cmd=str(argv), timeout=5.0)

    outcome = run_plan(plan, runner=stalled, timeout_s=5.0, attempts=2, sleeper=lambda _: None)
    assert not outcome.ok
    assert outcome.steps[0].returncode == -1 and outcome.steps[0].attempts == 2
    assert "timed out after 5s" in outcome.steps[0].stderr


def test_an_installer_that_cannot_be_started_is_a_failed_step_not_a_crash(facts: RuntimeFacts) -> None:
    """Measured: with no uv and no bootstrap step, the first command raised ``WinError 2`` out of `run_plan` itself."""
    plan = _plan(_absent(facts, "h5py"), upgrade=False)

    def absent(argv: object, **kwargs: object) -> object:
        raise FileNotFoundError(2, "The system cannot find the file specified")

    outcome = run_plan(plan, runner=absent, attempts=1)
    assert not outcome.ok
    assert outcome.steps[0].returncode == -1
    assert "FileNotFoundError" in outcome.steps[0].stderr
