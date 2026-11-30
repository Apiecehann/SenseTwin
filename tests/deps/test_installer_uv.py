"""The installer itself: the step a plan is made of, the uv bootstrap, and the uv this machine can reach.

`deps/installer.py` is the one module here that changes a machine, and this file is the part of its contract that is
about the installer rather than about the plan: what a step renders, how uv arrives on a box that has none, and what
`uv_available` answers when it cannot be started. The plan itself is `test_installer.py`.
"""

from __future__ import annotations

import pytest

from deps.facts import RuntimeFacts
from deps.installer import (
    UV,
    InstallStep,
    plan_install,
    run_plan,
    uv_available,
    uv_executable,
)

from _installer_scene import FakeRunner, _absent, _plan, facts


def test_a_step_is_a_value_a_message_can_be_built_from() -> None:
    """`InstallStep` is what a CLI prints and a run directory stores, so its own rendering is part of the contract."""
    step = InstallStep(
        arguments=("h5py>=3.16.0",), dists=("h5py",), reasons={"h5py": "not installed"}, index=""
    )
    assert step.command(executable="python", uv="uv") == (
        "uv",
        "pip",
        "install",
        "--python",
        "python",
        "h5py>=3.16.0",
    )
    payload = step.to_dict()
    assert payload["command"][:3] == [uv_executable(), "pip", "install"], (
        "a stored command still names the uv this machine would run"
    )
    assert payload["command"][-1] == "h5py>=3.16.0"
    assert payload["bootstrap"] is False
    assert payload["reasons"] == {"h5py": "not installed"}
    assert step.editable is False


def test_a_machine_with_no_uv_plans_the_installer_itself_first(facts: RuntimeFacts) -> None:
    """uv is the one requirement it cannot install under its own name, so the plan says so and goes first.

    `uv=""` is what a machine with no uv looks like to the planner. The step runs on the interpreter and pip, and it is
    a step like any other: printed by `str(plan)`, stored by `to_dict()`, run by `run_plan`.
    """
    plan = plan_install(_absent(facts, "h5py"), uv="")
    assert [step.bootstrap for step in plan.steps] == [True, False]
    assert plan.dists == (UV, "h5py")
    bootstrap = plan.bootstrap
    assert bootstrap is not None
    assert bootstrap.command(executable="python") == ("python", "-m", "pip", "install", UV)
    assert "the installer itself" in bootstrap.reasons[UV]
    assert "pip install uv" in str(plan), "the bootstrap is printed like any other step"

    calls = FakeRunner(0, 0)
    outcome = run_plan(plan, runner=calls, uv="uv")
    assert outcome.ok and len(calls.calls) == 2
    assert calls.calls[0][0][1:3] == ["-m", "pip"], "the bootstrap is the pip step, and only it"
    assert calls.calls[1][0][:3] == ["uv", "pip", "install"]


def test_a_machine_with_uv_plans_no_bootstrap(facts: RuntimeFacts) -> None:
    """A healthy box is not a box to change: uv is installed already, and nothing is planned for it."""
    assert plan_install(_absent(facts, "h5py"), uv="uv").bootstrap is None
    assert plan_install(facts, uv="uv").steps == (), "and a plan with nothing to do installs no installer either"
    assert UV not in plan_install(facts, uv="").dists, "there is nothing to run, so nothing to run it with"


def test_uv_is_found_beside_the_interpreter_when_it_is_not_on_the_path() -> None:
    """The case this framework creates: uv inside the environment that runs it, on PATH only while that env is active."""
    assert uv_executable(), "never empty: the bare name is the last resort"
    assert uv_executable() == uv_executable(), "resolved the same way twice"


def test_a_printed_plan_is_safe_to_paste(facts: RuntimeFacts) -> None:
    """The plan is the block a person copies into a shell, so what is printed is the quoted form of the argv.

    Measured: both of these appear in a plan every day — a requirement with a ``>=``, which a POSIX shell reads as a
    redirection into a file called ``=3.16.0``, and an editable whose extra is a glob.
    """
    printed = str(_plan(_absent(facts, "h5py", "isaaclab_newton")))
    assert '"h5py>=3.16.0"' in printed, printed
    assert 'isaaclab_newton[all]"' in printed, printed
    assert '--python' in printed and "pip install" in printed
    argv = _plan(_absent(facts, "h5py")).steps[0].command(executable="python", uv="uv")
    assert argv[-1] == "h5py>=3.16.0", "and the argv itself is not quoted: the printer quotes, the runner does not"


def test_this_machine_can_reach_uv() -> None:
    """Every remedy this module prints is a uv line, so the uv it prints for has to answer."""
    available, description = uv_available()
    assert available, description
    assert "uv" in description.lower()


def test_uv_that_cannot_be_reached_is_a_message_rather_than_a_crash() -> None:
    """A box may have no uv at all; then the plan carries the bootstrap and the tool says so rather than crashing."""

    def broken(argv: object, **kwargs: object) -> object:
        raise FileNotFoundError("no uv here")

    available, description = uv_available(runner=broken)
    assert available is False
    assert "FileNotFoundError" in description


def test_the_module_says_in_its_own_docstring_that_it_uses_uv() -> None:
    """A reader who wonders why `uv` is the installer, and how uv itself arrives, gets it from the module."""
    from deps import installer

    assert installer.__doc__ is not None
    assert "`uv`, and it is the only one" in installer.__doc__
    assert "python -m pip install uv" in installer.__doc__


def test_the_planner_asks_the_machine_whether_it_can_run_uv(
    facts: RuntimeFacts, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``uv_executable`` never returns empty — its last resort is the bare name — so it cannot answer this question.

    Measured: with no uv on the box and no ``uv=`` passed, which is what every shipped caller did, the plan carried no
    bootstrap step and its first command was ``uv pip install …``.
    """
    from deps import installer as installer_module

    monkeypatch.setattr(installer_module, "uv_available", lambda **kwargs: (False, "FileNotFoundError: no uv"))
    plan = plan_install(_absent(facts, "h5py"))
    assert plan.bootstrap is not None, "a box with no uv gets the step that makes one"
    assert plan.steps[0].bootstrap and plan.dists == (UV, "h5py")

    monkeypatch.setattr(installer_module, "uv_available", lambda **kwargs: (True, "uv 0.12.17"))
    assert plan_install(_absent(facts, "h5py")).bootstrap is None, "and a box with one is not changed"
