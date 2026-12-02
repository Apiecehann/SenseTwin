"""Installing what is missing, at the newest version the declaration allows.

The user-facing contract is one sentence: *check, and install whatever is missing*. This module is the second half of
it, and it is written around three decisions that make the difference between a helpful tool and a dangerous one.

**"As new as possible" is evaluated per pin, against that pin's own range.** Where the declaration has no ceiling, the
newest release is what ``pip install --upgrade`` resolves, which is the policy the framework states. Where the stack
imposes an exact pin — ``newton[sim]==1.6.0``, ``pyarrow==23.0.1`` — the newest *allowed* is that version and the plan
asks for exactly it, so an upgrade cannot quietly leave the stack's own pins behind.

**The torch wheel set is the machine's, and the plan is where a machine is known.** A CUDA line is not a tag on one
wheel set — each carries its own newest torch, so choosing a line is choosing wheels. The declaration names the *floor*
line (:data:`deps.pins.TORCH_INDEX`), because a declaration is data that has to read the same on every box and
``tools/deps.py --roots`` prints it without probing anything; this module asks :func:`deps.pins.pin_index` for each pin's
own index, which raises that line to the newest one the machine's driver supports
(:attr:`deps.facts.RuntimeFacts.driver_cuda`) and answers every other pin with the declaration's. It is a raise and not
a choice, so a driver that names no version — or one older than the floor — installs the floor, and a machine the
installed wheel is too old for is something the checks report rather than something an install papers over.

**A repair that would be a downgrade is never applied on its own.** Pin.auto marks ranges whose upgrade
requires review. Missing packages can still be installed; newer incompatible versions are reported rather than
silently downgraded.

**Native USD providers are separated by environment.** Simulation installs exclude usd-exchange through the
explicit project compatibility profile; URDF/MJCF converters and Exchange are installed in their own uv environment.
An old mixed installation first removes the shared owners and reinstalls usd-core before native verification.
The original upstream metadata discrepancy remains a warning (docs/01-dependencies section 16).

**A known wrong PyTorch build is replaced together with torchvision.** This includes a CPU wheel, a CUDA build
below the declared floor, and a build whose runtime exceeds the driver's reported support and cannot initialize.
The pair is resolved before its carriers; every step binds PyTorch packages to the selected uv backend. A device
failure without evidence of a build mismatch is reported rather than blindly retried with another wheel.

**A transfer that fails is tried again, because the network is not part of the declaration.** Measured rather than
assumed: the ``ovrtx`` wheel is 1,921 MB, and one attempt stalled at 1,378 MB with the process alive and its CPU frozen
for as long as it was left — and nothing in a single ``subprocess.run`` can tell that from a package that cannot be
installed. So a step is attempted :data:`DEFAULT_ATTEMPTS` times with :data:`DEFAULT_RETRY_DELAY_S` between, a timeout
is a failed *attempt* rather than a traceback, and the outcome records how many it took: "this took three goes" and
"this cannot be installed" are two different reports and a reader has to be able to tell them apart.

**Nothing is installed without being printed first.** :func:`plan_install` returns the exact command lines and
:func:`run_plan` is what executes them; the CLI prints the plan, runs it, and re-checks afterwards. ``dry_run=True``
stops after the printing, which is what a test and a cautious user both want.

**The installer is `uv`, and it is the only one.** ``uv`` is what the stack was already *built* with — every
``isaaclab*`` is a uv editable install over the vendored checkout — so using anything else to repair it would install
through a resolver the environment was not resolved by. The property that mattered about ``python -m pip`` is kept
rather than traded away: ``uv pip install --python <interpreter>`` names the interpreter explicitly, so the environment
that changes is the one running the framework, and no heuristic decides it.

**uv itself is the one thing `uv pip install` cannot install.** When the machine has none, the plan's first step is
``python -m pip install uv``: printed, run and reported like every other step, because the interpreter is named from
``sys.executable`` and pip is the only package manager left that can be asked for the one we want. Measured: uv's
isolated build is also what makes a vendored checkout's *version* legible — the same cuRobo clone reports
``0.8.0.post1.dev43`` under uv and the placeholder ``0.0.0`` from a ``--no-build-isolation`` build whose environment
lacks the ``setuptools_scm`` the checkout's own metadata derives its version with.

**A carried pin is repaired under its own name and not through its carrier.** Naming the carrier is a resolution of
its whole closure — measured, a dry run of ``isaaclab_visualizers[all]`` walks 120 distributions and would downgrade
``mujoco`` to 3.8.1 on the way past — and filling one gap should fill one gap. The plan says where the package
normally comes from, so that a reader who never named it knows why it is expected at all.

**A rendering path that was not chosen is not planned for, and its packages are not reported as missing.** The two RTX
paths are alternatives — one library and one app — so a machine has one of them by choice, and the pins of the other
are not candidates at all (:func:`deps.pins.pins_for_paths`). The choice is the caller's (``paths``); ``None`` asks the
probe what this machine has already begun, which is what makes a half-installed path a finding and an unstarted one
silence (``docs/01-dependencies`` §11). A path nothing has been installed for is still *named* in the plan, so a reader
who never chose one learns that it exists.

**What lives where.** This file is the planner's half: ``plan_install`` and the reasons it skips a pin,
``uv_available`` and ``install``. The siblings beside it hold the rest by subject — ``deps/installer_steps.py`` what a
plan is made of (``UV``, ``uv_executable``, ``InstallStep``, ``InstallPlan``) and ``deps/installer_run.py`` running one
(``StepOutcome``, ``InstallOutcome``, ``run_plan``, ``summary_lines``). Every name that was importable from here before
the split still is: it is re-exported among the imports below.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from sensetwin.sim.install.facts import RuntimeFacts, probe
from sensetwin.sim.install.install_policy import cuda_binding_mismatch, machine_pin, source_remedy, torch_repair_reason
from sensetwin.sim.install.pin_cuda import torch_cuda_line
from sensetwin.sim.install.installer_run import DEFAULT_ATTEMPTS, DEFAULT_RETRY_DELAY_S, DEFAULT_TIMEOUT_S, InstallOutcome, Runner, StepOutcome, _one_attempt, _tail, run_plan, summary_lines
from sensetwin.sim.install.installer_steps import UV, InstallPlan, InstallStep, uv_executable
from sensetwin.sim.install.pins import PYTHON, Pin, application_note, declared_paths, index_arguments, install_argument, pin_index, pins_for_paths, shell_quote

__all__ = [
    "DEFAULT_ATTEMPTS",
    "DEFAULT_RETRY_DELAY_S",
    "DEFAULT_TIMEOUT_S",
    "InstallOutcome",
    "InstallPlan",
    "InstallStep",
    "StepOutcome",
    "UV",
    "install",
    "plan_install",
    "run_plan",
    "uv_available",
    "uv_executable",
]


def _carried_note(pin: Pin) -> str:
    """Returns where a carried pin normally comes from, for a plan line, or nothing at all for a root.

    The plan installs the pin itself rather than its carrier, which is deliberate: naming one package cannot
    re-resolve the other hundred-odd the carrier's closure walks, and measured, a carrier refresh would downgrade
    ``mujoco`` on the way past. The note is there so a reader who never named the pin knows why it is expected.
    """
    if not pin.carried:
        return ""
    route = f"{pin.carried}[{pin.carried_extra}]" if pin.carried_extra else pin.carried
    return f" (normally carried by {route})"


def _needs_install(pin: Pin, facts: RuntimeFacts) -> tuple[bool, str]:
    """Returns whether a pin should be installed, and the reason either way."""
    entry = facts.distributions.get(pin.dist)
    if entry is None:
        return False, "the pin is not in the probe's facts"
    if pin.editable and not entry.editable_present:
        return False, f"the vendored checkout is missing: {pin.editable}; {source_remedy(pin)}"
    if not entry.installed:
        return True, "not installed"
    if not entry.importable:
        return True, f"installed but not importable: {entry.import_error}"
    if not pin.specifier:
        return False, ""
    from packaging.specifiers import SpecifierSet
    from packaging.version import InvalidVersion, Version

    try:
        installed = Version(entry.version or "")
    except InvalidVersion:
        return False, f"version {entry.version!r} could not be compared, so nothing was changed"
    if SpecifierSet(pin.specifier).contains(installed):
        return False, ""
    from sensetwin.sim.install.pins import bounds

    lowest, _ = bounds(pin.specifier)
    if lowest is not None and installed < lowest:
        return True, f"installed {entry.version} is below {pin.floor_name}"
    if not pin.auto:
        return False, (
            f"installed {entry.version} is outside {pin.floor_name}, and putting it back would be a downgrade this "
            "checker does not make on its own"
        )
    return False, f"installed {entry.version} is outside {pin.floor_name}"


def plan_install(
    facts: RuntimeFacts,
    *,
    upgrade: bool = False,
    dists: Iterable[str] | None = None,
    paths: Iterable[str] | None = None,
    uv: str | None = None,
) -> InstallPlan:
    """Builds the plan that brings the environment up to the declaration.

    Args:
        facts: What is installed now, from :func:`deps.facts.probe`.
        upgrade: Ask for the newest version each pin's own range allows, rather than only filling gaps. This is the
            "as new as possible" half of the policy, applied per pin.
        dists: Restrict the plan to these distributions. ``None`` considers every declared pin.
        paths: The rendering paths this machine chose. ``None`` asks the facts, which answer with the paths already
            begun (:func:`deps.facts.RuntimeFacts.present_paths`); an empty tuple plans nothing for either path. A
            path that was not chosen contributes neither a step nor a finding about a missing package — its pins are
            simply not this machine's business, and the plan names the paths it left out in its own header
            (``docs/01-dependencies`` §11).
        uv: The uv to plan with. ``None`` asks the machine whether it can run one (:func:`uv_available`); ``""`` states
            that this machine has none, which plans a bootstrap step ahead of everything else; any other value is that
            executable, taken as usable without asking.

    Returns:
        The plan. Empty when there is nothing to do, which is the common case on a healthy box.

    Raises:
        ValueError: If a path name is not one the declaration carries.
    """
    chosen = facts.present_paths() if paths is None else tuple(str(path) for path in paths)
    judged = tuple(machine_pin(pin, facts.driver_cuda) for pin in pins_for_paths(chosen))
    wanted = None if dists is None else {name.lower() for name in dists}
    candidates = [pin for pin in judged if wanted is None or pin.dist.lower() in wanted]
    if facts.usd_exchange_in_runtime and any(pin.environment for pin in candidates):
        if not any(pin.dist == "usd-core" for pin in candidates):
            candidates.append(next(pin for pin in judged if pin.dist == "usd-core"))

    # Whether this machine can run the installer at all is a question for the machine rather than for a path-shaped
    # guess. `uv_executable` never returns empty — its last resort is the bare name — so using it as an existence test
    # is a test that cannot fail: measured on a box with no uv, the shipped callers passed nothing, the plan carried no
    # bootstrap step, and its first command was `uv pip install …`, which is `WinError 2`.
    if uv is None:
        uv = uv_executable() if uv_available()[0] else ""

    # One index is the machine's rather than the declaration's, and `deps.pins.pin_index` is that rule: a CUDA line is a
    # property of the driver and not a version, so a torch wheel set is the machine's answer while every other pin's
    # index is the declaration's. The same call builds the remedy a report prints, which is what keeps a command and a
    # recommendation from naming two different indexes for one package. `tools/deps.py --roots` prints the declaration's
    # line instead for the same reason it probes nothing, and the plan is where a machine is known.

    by_index: dict[tuple[str, str, str], list[tuple[Pin, str]]] = {}
    order: list[tuple[str, str, str]] = []
    replace: set[str] = set()
    skipped: list[tuple[str, str]] = []

    def put(pin: Pin, reason: str) -> None:
        """Adds one pin to the step its own index set names, remembering the order those sets were first asked for."""
        key = (pin_index(pin, facts.driver_cuda), pin.extra_index, pin.environment)
        if key not in by_index:
            by_index[key] = []
            order.append(key)
        by_index[key].append((pin, reason))

    for pin in candidates:
        repair = torch_repair_reason(facts)
        if pin.dist in ("torch", "torchvision") and repair:
            replace.add(pin.dist)
            put(pin, repair + "; resolve the matching torch/torchvision pair from the selected backend")
            continue
        binding_problem = cuda_binding_mismatch(facts)
        if pin.dist == "cuda-core" and binding_problem:
            put(pin, binding_problem)
            continue
        if pin.dist == PYTHON:
            # No index has this interpreter in it: PyPI's `python` is a different, unrelated package, and
            # `--upgrade` used to ask for it. The version is still checked, by OSL-VER-002 rather than here.
            skipped.append((pin.dist, "the interpreter is not something an installer can replace"))
            continue
        if pin.app:
            # An **application** is not installed by this framework at all: it is a release a person downloads and
            # points `Pin.app` at, and `deps.app` is what starts a run inside it. The plan therefore names the route
            # rather than a command, and it names the same one the report's remedy and `--roots` do
            # (`deps.pins.application_note`) — including when the app is *absent*, which for a wheel would be the one
            # case an installer acts on. Measured for this pin: installing the bundle it declares resolves 149
            # packages and uninstalls 41 of this environment's, torch among them.
            skipped.append((pin.dist, application_note(pin)))
            continue
        entry = facts.distributions.get(pin.dist)
        if pin.dist == "usd-core" and entry is not None and entry.installed and not entry.importable:
            replace.add(pin.dist)
        present = bool(entry is not None and entry.present)
        if upgrade:
            if not pin.auto:
                skipped.append(
                    (
                        pin.dist,
                        "as-new-as-possible is not this checker's call here: this pin's repair is a judgement call "
                        "rather than a gap to fill",
                    )
                )
                continue
            if not present and entry is not None and pin.editable and not entry.editable_present:
                skipped.append(
                    (pin.dist, f"the vendored checkout is missing: {pin.editable}; {source_remedy(pin)}")
                )
                continue
            reason = f"upgrade to the newest version {pin.specifier or 'available'} allows" + _carried_note(pin)
            put(pin, reason)
            continue
        needed, reason = _needs_install(pin, facts)
        if needed:
            put(pin, reason + _carried_note(pin))
        elif reason:
            skipped.append((pin.dist, reason))

    # The two paths nothing installed, said out loud rather than left out: a reader who never named one should learn
    # here that a whole rendering path exists, and what to type to get it. It is in the plan's *header* rather than in
    # a skip line, because it is the setting every other line follows from and because an empty plan prints no skips.
    steps: list[InstallStep] = []
    # Declaration order, not index order. A step's place in the plan decides what exists when the next one resolves,
    # and the one ordering that matters is `torch`: it is declared before everything that carries it, so its wheel set
    # is installed before the step whose `isaaclab` requirement would otherwise settle for the CPU build. Sorting by
    # index put the default index first, which is the measured bug — and `InstallPlan.steps` has claimed declaration
    # order in its docstring the whole time.
    for index, extra_index, environment in order:
        entries = by_index[(index, extra_index, environment)]
        if environment:
            from sensetwin.sim.install.converter_env import environment_python
            if not environment_python(facts.executable).is_file():
                steps.append(InstallStep(
                    arguments=(), dists=(), environment=environment, operation="venv",
                ))
        arguments: list[str] = ["packaging"] if environment else []
        names: list[str] = []
        reasons: dict[str, str] = {}
        for pin, reason in entries:
            arguments.extend(install_argument(pin))
            names.append(pin.dist)
            reasons[pin.dist] = reason
        if environment and "usd-exchange" not in names:
            arguments.append(next(pin.floor_name for pin in judged if pin.dist == "usd-exchange"))
        steps.append(
            InstallStep(
                arguments=tuple(arguments),
                dists=tuple(names),
                reasons=reasons,
                index=index,
                torch_backend="" if environment else torch_cuda_line(facts.driver_cuda),
                overrides="" if environment else str(Path(__file__).with_name("overrides.txt")),
                excludes="" if environment else str(Path(__file__).with_name("excludes.txt")),
                environment=environment,
                extra_index=extra_index,
                editable=all(pin.editable for pin, _ in entries),
                reinstall=tuple(name for name in names if name in replace),
            )
        )
    migration = facts.usd_exchange_in_runtime and (
        wanted is None or "usd-core" in wanted or any(pin.environment for pin in candidates)
    )
    if migration:
        old = ("urdf-usd-converter", "mujoco-usd-converter", "usd-exchange")
        steps.insert(0, InstallStep(
            arguments=old, dists=old, operation="uninstall",
            reasons={name: "move conversion out of the simulation USD environment" for name in old},
        ))
    if steps and not uv:
        # A machine with no uv has no way to run any of the steps above, so the first thing the plan does is make one.
        # Deliberately only when there is something to install: a box that needs nothing is not a box to change.
        steps.insert(
            0,
            InstallStep(
                arguments=(UV,),
                dists=(UV,),
                reasons={UV: "the installer itself: nothing here installs anything without it"},
                bootstrap=True,
            ),
        )
    return InstallPlan(
        steps=tuple(steps), skipped=tuple(skipped), paths=chosen, upgrade=bool(upgrade), checked=len(candidates)
    )


def install(
    facts: RuntimeFacts | None = None,
    *,
    upgrade: bool = False,
    dists: Iterable[str] | None = None,
    paths: Iterable[str] | None = None,
    dry_run: bool = False,
    deep: bool = True,
    timeout_s: float | None = DEFAULT_TIMEOUT_S,
    attempts: int = DEFAULT_ATTEMPTS,
    retry_delay_s: float = DEFAULT_RETRY_DELAY_S,
    runner: Runner | None = None,
    sleeper: Callable[[float], None] | None = None,
    uv: str | None = None,
) -> tuple[InstallPlan, InstallOutcome]:
    """Plans and runs the repair, in one call.

    Args:
        facts: What is installed now. ``None`` probes the machine.
        upgrade: Ask for the newest version each pin's range allows.
        dists: Restrict the plan to these distributions.
        paths: The rendering paths this machine chose. ``None`` asks the facts (:func:`plan_install`).
        dry_run: Plan without executing.
        deep: Whether an implicit probe imports the stack.
        timeout_s: Per-attempt limit [s].
        attempts: How many times one invocation is attempted before it is a failure.
        retry_delay_s: How long to wait between attempts [s].
        runner: Injectable command runner, for a test.
        sleeper: Injectable pause between attempts, for a test.
        uv: The uv to plan with, on :func:`plan_install`'s terms.

    Returns:
        The plan that was built and the outcome of running it.
    """
    resolved = facts if facts is not None else probe(deep=deep)
    plan = plan_install(resolved, upgrade=upgrade, dists=dists, paths=paths, uv=uv)
    outcome = run_plan(
        plan,
        dry_run=dry_run,
        timeout_s=timeout_s,
        attempts=attempts,
        retry_delay_s=retry_delay_s,
        runner=runner,
        sleeper=sleeper,
    )
    return plan, outcome


def uv_available(*, runner: Runner | None = None, timeout_s: float = 60.0, uv: str | None = None) -> tuple[bool, str]:
    """Returns whether this machine can run uv, and what it says.

    A box can have no uv at all, which is not a failure of the environment but a first step the plan already carries:
    the caller says so and prints the plan, rather than reporting an install that cannot run. A uv that *is* present
    and exits non-zero is a different finding, and the description is its own words.

    Args:
        runner: Injectable command runner.
        timeout_s: How long to wait [s].
        uv: The uv to ask. Defaults to :func:`uv_executable`.

    Returns:
        ``(available, description)``.
    """
    run = runner if runner is not None else subprocess.run
    try:
        result = run(
            [uv if uv is not None else uv_executable(), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - any failure means "not usable", and the message is the answer
        return False, f"{type(exc).__name__}: {exc}"
    if int(getattr(result, "returncode", 1)) != 0:
        return False, (getattr(result, "stderr", "") or "").strip() or "uv exited non-zero"
    return True, (getattr(result, "stdout", "") or "").strip()
