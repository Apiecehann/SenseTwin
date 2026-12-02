"""The plan's vocabulary: the installer it names and the steps it would run.

:data:`UV` and :func:`uv_executable` are the one installer this framework uses, and how a machine is asked for
it; :class:`InstallStep` and :class:`InstallPlan` are the two frozen values :func:`deps.installer.plan_install`
builds and every other part of the installer reads. They are here rather than beside the planner because they
say what an install *is* while the planner decides *which* one to make, and because the runner in
:mod:`deps.installer_run` needs them without needing the planner.
"""

from __future__ import annotations

import os
import shutil
import sys
import sysconfig
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from sensetwin.sim.install.pins import declared_paths, index_arguments, shell_quote


#: The installer's name. Everything this module installs goes through it, and it is the one distribution whose own
#: installation cannot: :func:`plan_install` plans ``python -m pip install uv`` ahead of the rest when it is absent.
UV = "uv"


def uv_executable() -> str:
    """Returns the uv to invoke: the one on PATH, then the one beside the interpreter, then its bare name.

    The first answer is what a person who installed uv themselves has. The second is the case this framework most often
    creates: uv installed into the environment that runs the framework, whose ``Scripts``/``bin`` directory is on PATH
    only while that environment is *activated* — and a tool invoked by absolute path from another environment is not
    (measured: ``uv`` was already installed in this box's environment and not on this shell's PATH). The bare name is
    the last resort, and it is also what the plan prints before a bootstrap step has created anything to point at.

    Returns:
        A command name or path, never empty.
    """
    found = shutil.which(UV)
    if found:
        return found
    scripts = sysconfig.get_path("scripts")
    if scripts:
        beside = Path(scripts) / (f"{UV}.exe" if os.name == "nt" else UV)
        if beside.is_file():
            return str(beside)
    return UV


@dataclass(frozen=True)
class InstallStep:
    """One installer invocation: every pin that shares a wheel index, and why each is in it.

    Grouped by index rather than one invocation per pin because a resolver asked for the whole set at once resolves it
    once — and because a group of one is what a person would type for ``--index-url`` and not for anything else.

    Attributes:
        arguments: What follows ``uv pip install``, one entry per pin in declaration order.
        dists: The distributions those arguments install, for a message.
        reasons: Why each one is in the step, keyed by distribution.
        index: The wheel index to install from, or empty for the default.
        extra_index: A second index the pins' own distributions come from while their requirements come from the
            first, or empty. Where it is set the step also states ``--index-strategy unsafe-best-match``, because a
            package on one index whose dependencies are only on the other is a resolution uv refuses by default — the
            two flags are one decision and are emitted together.
        editable: Whether every argument is an editable checkout.
        bootstrap: Whether this step installs the installer itself, which is the one requirement an installer cannot
            satisfy under its own name — it runs on the interpreter and pip.
        excludes: Project resolver exclusions for the simulation compatibility profile.
        environment: Empty for the simulation interpreter, or the isolated converter environment.
        operation: Install packages, create the converter venv, or uninstall conflicting old providers.
        torch_backend: Explicit uv PyTorch backend for simulation steps and their transitive requirements.
        overrides: Project-owned resolver overrides for the declared Newton migration.
        reinstall: The distributions this step must *replace* rather than merely satisfy, emitted as
            ``--reinstall-package``. Used for a known wrong PyTorch build, even when its version satisfies
            the declared range. Torchvision is resolved with it to keep the pair compatible.
    """

    arguments: tuple[str, ...]
    dists: tuple[str, ...]
    reasons: Mapping[str, str] = field(default_factory=dict)
    index: str = ""
    extra_index: str = ""
    editable: bool = False
    bootstrap: bool = False
    reinstall: tuple[str, ...] = ()
    torch_backend: str = ""
    constraints: str = ""
    overrides: str = ""
    excludes: str = ""
    environment: str = ""
    operation: str = "install"

    def command(self, *, executable: str | None = None, uv: str | None = None) -> tuple[str, ...]:
        """Returns the full command line this step runs.

        Args:
            executable: The interpreter to invoke. Defaults to the one running the framework.
            uv: The uv to invoke. Defaults to :func:`uv_executable`, resolved *here* rather than when the step was
                built, so that the steps after a bootstrap step use the uv the bootstrap just installed.

        Returns:
            The argv, ready for ``subprocess`` and for a person to copy.
        """
        interpreter = executable or sys.executable
        if self.bootstrap:
            return (interpreter, "-m", "pip", "install", UV)
        installer = uv if uv is not None else uv_executable()
        if self.operation == "venv":
            from sensetwin.sim.install.converter_env import environment_root
            return (installer, "venv", "--python", interpreter, str(environment_root(executable)))
        if self.environment:
            from sensetwin.sim.install.converter_env import environment_python
            interpreter = str(environment_python(executable))
        if self.operation == "uninstall":
            return (installer, "pip", "uninstall", "--python", interpreter, *self.arguments)
        argv = [installer, "pip", "install", "--python", interpreter]
        # One spelling of the index flags, shared with the remedy a report prints and with `--roots` (`deps.pins`),
        # so a package that comes from a second index cannot be planned from PyPI alone by one of the three.
        # uv binds torch/torchvision to the explicit backend itself. Making that
        # wheel server the default index would also force generic dependencies
        # (e.g. filelock) onto its incomplete mirror instead of PyPI.
        backend_index = f"https://download.pytorch.org/whl/{self.torch_backend}"
        index = "" if self.torch_backend and self.index == backend_index else self.index
        argv += list(index_arguments(index, self.extra_index))
        if self.torch_backend:
            argv += ["--torch-backend", self.torch_backend]
        if self.constraints:
            argv += ["--constraint", self.constraints]
        if self.overrides:
            argv += ["--overrides", self.overrides]
        if self.excludes:
            argv += ["--excludes", self.excludes]
        for name in self.reinstall:
            argv += ["--reinstall-package", name]
        argv += list(self.arguments)
        return tuple(argv)

    def to_dict(self) -> dict[str, Any]:
        """Returns the step as JSON-serialisable data.

        Returns:
            The distributions, the arguments, the index and the reasons.
        """
        return {
            "dists": list(self.dists),
            "arguments": list(self.arguments),
            "index": self.index,
            "extra_index": self.extra_index,
            "editable": self.editable,
            "bootstrap": self.bootstrap,
            "reinstall": list(self.reinstall),
            "torch_backend": self.torch_backend,
            "overrides": self.overrides,
            "constraints": self.constraints,
            "excludes": self.excludes,
            "environment": self.environment,
            "operation": self.operation,
            "reasons": dict(self.reasons),
            "command": list(self.command()),
        }


@dataclass(frozen=True)
class InstallPlan:
    """What the installer would do, and what it deliberately would not.

    Attributes:
        steps: The invocations, in declaration order of their first pin.
        skipped: ``(dist, reason)`` for every pin that was a candidate and is not in a step.
        paths: The rendering paths the plan was built for, so a reader can see which pins were never in question.
        upgrade: Whether the plan asks for the newest allowed version of everything it names.
        checked: How many pins were considered.
    """

    steps: tuple[InstallStep, ...]
    skipped: tuple[tuple[str, str], ...] = ()
    paths: tuple[str, ...] = ()
    upgrade: bool = False
    checked: int = 0

    @property
    def empty(self) -> bool:
        """Returns whether the plan would run nothing."""
        return not self.steps

    @property
    def paths_not_chosen(self) -> tuple[str, ...]:
        """Returns the declared rendering paths this plan was not built for."""
        return tuple(path for path in declared_paths() if path not in self.paths)

    @property
    def bootstrap(self) -> InstallStep | None:
        """Returns the step that installs uv itself, or ``None`` when the machine already had one."""
        for step in self.steps:
            if step.bootstrap:
                return step
        return None

    @property
    def dists(self) -> tuple[str, ...]:
        """Returns every distribution the plan would install."""
        return tuple(dist for step in self.steps for dist in step.dists)

    def commands(self) -> tuple[tuple[str, ...], ...]:
        """Returns every command line the plan would run.

        Returns:
            One argv per step.
        """
        return tuple(step.command() for step in self.steps)

    def to_dict(self) -> dict[str, Any]:
        """Returns the plan as JSON-serialisable data.

        Returns:
            The steps, the skips, the rendering paths and whether it is an upgrade.
        """
        return {
            "upgrade": self.upgrade,
            "checked": self.checked,
            "empty": self.empty,
            "dists": list(self.dists),
            "paths": list(self.paths),
            "paths_not_chosen": list(self.paths_not_chosen),
            "steps": [step.to_dict() for step in self.steps],
            "skipped": [{"dist": dist, "reason": reason} for dist, reason in self.skipped],
        }

    def __str__(self) -> str:
        """Returns the plan as the block a person reads before agreeing to it.

        The commands are printed *quoted*, because this is the block a person copies into a shell: ``h5py>=3.16.0``
        redirects its own output into ``=3.16.0`` and ``[all]`` is a glob. The stored form is the argv it stands for —
        :meth:`to_dict` keeps the arguments, not this rendering — and the outcome echoes what actually ran. Which
        rendering paths the plan was built for, and which it was not, is in the header rather than in a skip line,
        because it is the setting every other line follows from — and an empty plan prints no skip lines at all.
        """
        chosen = ", ".join(self.paths) or "none"
        not_chosen = self.paths_not_chosen
        tail = f"; not chosen: {', '.join(not_chosen)}" if not_chosen else ""
        header = f"rendering paths: {chosen}{tail}"
        if self.empty:
            return f"nothing to install ({self.checked} pins checked; {header})"
        lines = [f"{len(self.dists)} pin(s) to install, in {len(self.steps)} command(s); {header}:"]
        for step in self.steps:
            lines.append("  " + " ".join(shell_quote(part) for part in step.command()))
            for dist in step.dists:
                lines.append(f"      {dist}: {step.reasons.get(dist, '')}")
        for dist, reason in self.skipped:
            lines.append(f"  skipped {dist}: {reason}")
        return "\n".join(lines)
