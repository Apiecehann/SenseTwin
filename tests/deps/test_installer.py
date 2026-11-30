"""The installer: what it plans, what it refuses to plan, and that it never acts without being printed.

The installer is the one part of this module that changes a machine, so its tests are almost all about the *plan* —
which is pure data, built from synthetic facts, and assertable down to the exact argv. Three properties are the whole
contract:

* **"as new as possible" is per pin.** A pin with no ceiling is upgraded to whatever the index offers; a pin the stack
  pins exactly is asked for at that exact version, so an upgrade cannot leave the stack's own pins behind.
* **a downgrade is never planned on its own.** `mujoco` here is newer than Newton declares, and the plan reports it as
  skipped with the reason rather than installing an older one. A package that is *absent* is always installed: there is
  nothing to downgrade.
* **nothing runs that was not printed** — `dry_run` returns before the runner is reached, and the tests assert that by
  passing a runner that raises if it is called.

The installer is **uv**, and it is the only one; the single exception is uv itself, which the plan installs with pip
ahead of everything else on a machine that has none. A plan's shape therefore depends on where it is built, so every
test that asserts a shape states `uv="uv"` through `_plan` rather than letting the box running the suite decide.

No test in this file installs anything. That is deliberate: this suite runs inside the environment it validates, and a
suite that repairs its own environment can only ever report on the environment it just changed.

**This file is the plan; the subject is split across the files beside it.** The installer itself - the step a plan is
made of, the uv bootstrap and the uv this machine can reach - is `test_installer_uv.py`, and running a plan - the dry
run, the runner, the outcome and the attempts a failed transfer gets - is `test_installer_runs.py`. The facts every
case here is planned from, and the helpers that rewrite them, are `_installer_scene.py`.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from deps.facts import RuntimeFacts
from deps.pins import (
    NVIDIA_INDEX,
    PATH_ISAAC_SIM,
    PATH_OVRTX,
    application_note,
    declared_paths,
    declared_pins,
    editable_path,
    pin_for,
    pins_for_paths,
    torch_index,
    torch_cuda_line,
)

from _installer_scene import _absent, _plan, _versioned, facts


def test_a_healthy_box_has_nothing_to_do(facts: RuntimeFacts) -> None:
    """The common case must be empty, and it must still say how much it looked at.

    The path is the first this machine has begun rather than a constant, because "healthy" is a statement about the
    paths the machine has: asking for a path it never began is work to do, and the plan below would be a repair rather
    than an observation. Naming one path and leaving the other out is what makes the count and the header statements
    about the choice rather than about this box (``docs/01-dependencies`` §11).
    """
    judged = facts.present_paths()[:1]
    left_out = tuple(path for path in declared_paths() if path not in judged)
    plan = _plan(facts, paths=judged)
    assert plan.empty
    assert plan.checked == len(pins_for_paths(judged))
    assert plan.paths == judged and plan.paths_not_chosen == left_out
    assert plan.dists == ()
    assert "nothing to install" in str(plan)
    header = f"rendering paths: {', '.join(judged) or 'none'}"
    if left_out:
        header += f"; not chosen: {', '.join(left_out)}"
    assert header in str(plan)


def test_a_missing_core_package_is_planned_with_its_index(facts: RuntimeFacts) -> None:
    """torch is not on PyPI in the build this box needs, so the plan has to carry the wheel index."""
    plan = _plan(_absent(facts, "torch"))
    assert plan.dists == ("torch",)
    step = plan.steps[0]
    assert step.index == torch_index(facts.driver_cuda), "the machine's line, not the declaration's floor"
    assert step.arguments == ("torch>=2.10",)
    assert step.command(executable="python", uv="uv") == (
        "uv",
        "pip",
        "install",
        "--python",
        "python",
        "--torch-backend",
        torch_cuda_line(facts.driver_cuda),
        "--overrides",
        step.overrides,
        "--excludes",
        step.excludes,
        "torch>=2.10",
    )
    assert step.reasons["torch"] == "not installed"


def test_a_missing_package_without_a_ceiling_is_asked_for_at_its_floor(facts: RuntimeFacts) -> None:
    """With no declared ceiling, uv resolves the newest release — which is the stated policy, not an accident."""
    plan = _plan(_absent(facts, "h5py"))
    assert plan.steps[0].arguments == ("h5py>=3.16.0",)
    assert plan.steps[0].index == ""


def test_the_newton_pin_installs_the_extra_that_carries_the_solvers(facts: RuntimeFacts) -> None:
    """Installing plain `newton` would leave the solver out entirely, so the plan asks for the extra."""
    plan = _plan(_absent(facts, "newton"))
    assert plan.steps[0].arguments == ("newton[sim]==1.6.0",)


def test_an_editable_pin_installs_from_the_vendored_checkout(facts: RuntimeFacts) -> None:
    """The PyPI `isaaclab` is a different package, so the plan names the path with `-e`."""
    plan = _plan(_absent(facts, "isaaclab"))
    step = plan.steps[0]
    assert step.editable is True
    assert step.arguments == ("-e", str(editable_path(pin_for("isaaclab"))))


@pytest.mark.parametrize("upgrade", [False, True])
@pytest.mark.parametrize("dist,root", [
    ("isaaclab", "thrid-party/IsaacLab"),
    ("nvidia-curobo", "thrid-party/curobo"),
])
def test_missing_source_uses_the_same_reviewed_route_in_plan_and_check(facts, upgrade, dist, root):
    """A missing source must not suggest installing an unreviewed upstream tip."""
    from deps.checks_env import _check_presence

    facts = _absent(facts, dist)
    distributions = dict(facts.distributions)
    distributions[dist] = replace(distributions[dist], editable_present=False)
    facts = replace(facts, distributions=distributions)
    plan = _plan(facts, upgrade=upgrade)
    reason = dict(plan.skipped)[dist]
    check = _check_presence(facts, (pin_for(dist),))

    assert reason.startswith("the vendored checkout is missing: ")
    assert pin_for(dist).editable in reason
    assert f"declared source at {root}" in reason
    assert "README.md (Source dependencies)" in reason
    assert check.remedy in reason
    assert "git clone " not in reason
    assert not any(dist in step.dists for step in plan.steps)


def test_an_old_version_is_installed_and_a_newer_one_is_left_alone(facts: RuntimeFacts) -> None:
    """The two sides again, now as actions: too old is repaired, newer than declared is reported and untouched."""
    old = _plan(_versioned(facts, "numpy", "1.26.4"))
    assert old.dists == ("numpy",)
    assert old.steps[0].arguments == ("numpy>=2",)

    newer = _plan(_versioned(facts, "mujoco", "3.13.0"))
    assert newer.empty
    reasons = dict(newer.skipped)
    assert "downgrade" in reasons["mujoco"] and "3.13.0" in reasons["mujoco"]


def test_an_installed_package_that_cannot_be_imported_is_reinstalled(facts: RuntimeFacts) -> None:
    """The failure the metadata cannot see, and the reason the plan does not trust a version alone."""
    replaced = dict(facts.distributions)
    replaced["h5py"] = replace(replaced["h5py"], importable=False, import_error="h5py: ImportError: broken")
    plan = _plan(replace(facts, distributions=replaced))
    assert plan.dists == ("h5py",)
    assert "not importable" in plan.steps[0].reasons["h5py"]


def test_a_version_that_cannot_be_compared_changes_nothing(facts: RuntimeFacts) -> None:
    """Reinstalling on the strength of a version string nothing can parse would be a guess, so the plan declines."""
    plan = _plan(_versioned(facts, "torch", "not-a-version"))
    assert "torch" not in plan.dists
    assert any(dist == "torch" and "could not be compared" in reason for dist, reason in plan.skipped)


def test_dists_restricts_the_plan_and_the_unrestricted_case_is_every_pin(facts: RuntimeFacts) -> None:
    """`--dists` is what a user reaches for when they know which package they broke."""
    facts = _absent(facts, "h5py", "pyarrow")
    assert set(_plan(facts).dists) == {"h5py", "pyarrow"}
    assert _plan(facts, dists=["pyarrow"]).dists == ("pyarrow",)
    assert _plan(facts, dists=[]).empty, "an empty selection is not 'everything'"


def test_an_upgrade_step_asks_for_every_auto_pin_except_the_downgrade(facts: RuntimeFacts) -> None:
    """"As new as possible" over the whole table, minus the one pin whose repair is a judgement call.

    Both rendering paths are stated, because ``--upgrade`` over an unchosen path is a plan for a package this machine
    never asked for: the app is a candidate here only because the test asked for its path.
    """
    plan = _plan(facts, upgrade=True, paths=declared_paths())
    assert plan.upgrade is True
    assert "mujoco" not in plan.dists
    assert any(dist == "mujoco" for dist, _ in plan.skipped)
    assert len(plan.dists) == len(declared_pins()) - 3, (
        "minus the judgement call, minus the interpreter, and minus the app - which is not a package any installer "
        "here puts on a machine (`deps.pins.application_note`)"
    )
    assert {step.index for step in plan.steps} == {"", torch_index(facts.driver_cuda)}, (
        "grouped by index, not one command per pin"
    )
    torch_step = next(step for step in plan.steps if step.index)
    assert isinstance(torch_step.arguments, tuple) and "torch>=2.10" in torch_step.arguments
    assert all("newest" in step.reasons[dist] for step in plan.steps for dist in step.dists)


def test_the_interpreter_is_never_planned(facts: RuntimeFacts) -> None:
    """`python` is a distribution on PyPI and a different package entirely, so `--upgrade` must never ask for it.

    This was a real plan -- ``pip install --upgrade "python>=3.12,<3.14"``, which resolves to a build tool with
    nothing to do with the interpreter running the framework. The version is still checked; it is OSL-VER-002's
    question, because no installer on this machine owns the answer.
    """
    plan = _plan(facts, upgrade=True)
    assert "python" not in plan.dists
    assert not any("python" in argument for step in plan.steps for argument in step.arguments)
    assert dict(plan.skipped)["python"] == "the interpreter is not something an installer can replace"
    assert _plan(_versioned(facts, "python", "3.9.1")).empty, "and it is not repaired either"
    assert dict(_plan(_versioned(facts, "python", "3.9.1")).skipped)["python"] == (
        "the interpreter is not something an installer can replace"
    )


def test_a_carried_pin_is_planned_under_its_own_name_with_its_route_in_the_reason(facts: RuntimeFacts) -> None:
    """Filling one gap fills one gap — and says where the package comes from, which a reader never named."""
    plan = _plan(_absent(facts, "pyarrow"))
    assert plan.steps[0].arguments == ("pyarrow==23.0.1",)
    assert plan.steps[0].reasons["pyarrow"] == "not installed (normally carried by isaaclab_visualizers[all])"
    two_hops = _plan(_absent(facts, "mujoco"))
    assert two_hops.steps[0].arguments == ("mujoco~=3.12.0",)
    assert two_hops.steps[0].reasons["mujoco"] == "not installed (normally carried by newton[sim])"


# --------------------------------------------------------------------------------------------------------------------
# The rendering paths (§11): a path nobody chose is not planned for, and the app's path needs two indexes to resolve.
# --------------------------------------------------------------------------------------------------------------------


def test_the_plan_asks_the_machine_which_paths_it_has_by_default(facts: RuntimeFacts) -> None:
    """``paths=None`` is the default and it is a question, not an answer: the probe's own paths are what get planned.

    The difference matters on a box where nothing is installed yet: ``auto`` plans neither path, and a plan that
    silently insisted on either would turn an unused rendering path into a 2 GB install.
    """
    assert _plan(facts).paths == facts.present_paths()


def test_a_path_nobody_chose_is_planned_for_by_nobody(facts: RuntimeFacts) -> None:
    """The rule, on the plan: not a step, not a skip, and not a package reported as missing."""
    plan = _plan(facts, paths=())
    assert plan.empty and plan.checked == len(pins_for_paths(())) == len(declared_pins()) - 3
    assert "isaacsim" not in plan.dists
    assert not any(dist == "isaacsim" for dist, _ in plan.skipped), "an unchosen path is not a missing package"
    assert plan.paths_not_chosen == (PATH_OVRTX, PATH_ISAAC_SIM)
    assert "rendering paths: none; not chosen: ovrtx, isaac_sim" in str(plan)


def test_choosing_the_apps_path_names_the_route_and_plans_no_install(facts: RuntimeFacts) -> None:
    """A chosen path's app is a *route*, not a step: this framework does not install an application.

    The plan says so where it would otherwise print nothing, because a reader who chose the path and got an empty plan
    could not tell "already there" from "this tool cannot put it there". Measured: the requirement the pin declares
    resolves **149** packages against this environment and uninstalls **41** of them, replacing the cu132 ``torch`` with
    PyPI's default wheel — so the line uv would be asked to run is one this plan must not run, and printing it as a
    remedy would be worse (`deps.pins.application_note`).
    """
    plan = _plan(facts, paths=(PATH_ISAAC_SIM,))
    assert plan.dists == ()
    assert dict(plan.skipped)["isaacsim"] == application_note(pin_for("isaacsim"))
    assert {"dist": "isaacsim", "reason": application_note(pin_for("isaacsim"))} in plan.to_dict()["skipped"], (
        "the reason is on the plan's record even though it draws no step: an empty plan prints no skip lines, and a "
        "reader who chose this path has to be able to tell 'already there' from 'this tool cannot put it there' - "
        "which is what `deps.checks`'s own report says in words"
    )
    assert NVIDIA_INDEX not in str(plan), "no index has this app in it as far as this plan is concerned"
    assert plan.to_dict()["paths_not_chosen"] == [PATH_OVRTX]


# --------------------------------------------------------------------------------------------------------------------
# A repair that is a *build* rather than a version, and a transfer that has to be tried again.
# --------------------------------------------------------------------------------------------------------------------


def _cpu_torch(facts: RuntimeFacts, version: str = "2.14.0+cpu") -> RuntimeFacts:
    """Returns the facts as the measured broken box: a device is present and torch was built for the CPU."""
    return replace(_versioned(facts, "torch", version), cuda_version="", cuda_available=False)


def test_a_cpu_torch_is_replaced_rather_than_satisfied(facts: RuntimeFacts) -> None:
    """Measured: ``torch 2.14.0+cpu`` satisfies ``>=2.10``, so a plan that only fills gaps plans nothing at all."""
    assert _plan(facts).empty, "the healthy box this suite runs on plans nothing"
    broken = _cpu_torch(facts)
    plan = _plan(broken)
    assert len(plan.steps) == 1 and plan.steps[0].dists == ("torch", "torchvision")
    step = plan.steps[0]
    assert step.index == torch_index(broken.driver_cuda), "the wheel set comes from the driver's own line"
    assert step.reinstall == ("torch", "torchvision"), "present and satisfying, and still the wrong build"
    argv = step.command(executable="python", uv="uv")
    assert argv[argv.index("--reinstall-package") + 1] == "torch"
    assert "no CUDA runtime" in step.reasons["torch"]


def test_the_cuda_step_runs_before_the_step_whose_carrier_declares_torch(facts: RuntimeFacts) -> None:
    """Measured: with ``isaaclab`` in an earlier step, uv answers ``torch>=2.10`` with the wheel already installed."""
    plan = _plan(_absent(_cpu_torch(facts), "isaaclab", "h5py"))
    assert len(plan.steps) >= 2, "there is a carrier to install as well"
    assert plan.steps[0].dists == ("torch", "torchvision"), "the wheel set first, or the carrier settles for the other one"
    assert any("isaaclab" in step.dists for step in plan.steps[1:]), "and the carrier's step comes after it"


def test_a_cpu_torch_on_a_machine_with_no_device_is_left_alone(facts: RuntimeFacts) -> None:
    """A CPU wheel is the right wheel on a box with no NVIDIA hardware, and that box is ``OSL-VER-007``'s finding."""
    blind = replace(_cpu_torch(facts), gpu_name="", driver_cuda="")
    assert "torch" not in _plan(blind).dists
