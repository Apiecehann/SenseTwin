"""What a finding hands back: the severity a tier earns, and the command or route that repairs it.

The install line is stated once here rather than in each check that needs one, because a remedy is read on a shell that
may have no environment activated and the interpreter it must name is the same in every caller.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

from sensetwin.sim.install.checks_report import Severity
from sensetwin.sim.install.install_policy import machine_pin, source_remedy
from sensetwin.sim.install.pin_cuda import torch_cuda_line
from sensetwin.sim.install.installer import uv_executable
from sensetwin.sim.install.pins import Pin, Tier, index_arguments, install_argument, pin_index, shell_quote


def _severity_for(tier: Tier) -> Severity:
    """Returns the severity of a missing or unsatisfied package of one tier, before ``strict`` is applied."""
    return Severity.FAIL if tier in (Tier.CORE, Tier.STACK) else Severity.WARN


def _route(pin: Pin) -> str:
    """Returns a carried pin's route, e.g. ``"isaaclab_visualizers[all]"``, or its own name when it is a root."""
    if not pin.carried:
        return pin.dist
    return f"{pin.carried}[{pin.carried_extra}]" if pin.carried_extra else pin.carried


def _install_command(pin: Pin, *, cuda: str = "", reinstall: Sequence[str] = ()) -> str:
    """Returns the copy-pasteable install line for one pin.

    The interpreter is named, because a remedy is read on a shell that may have no environment activated — the line has
    to change the environment the framework runs in, not the one the reader happens to be standing in.

    Args:
        pin: The pin the command installs.
        cuda: What the machine's driver reports, so that the index this line names is the line this machine installs
            from. Empty is the declaration's own answer, which is what a caller with no machine facts gets.
        reinstall: Distributions the line has to *replace* rather than merely satisfy. Non-empty for a ``torch``
            installed as a CPU build, which its range accepts and which is still the wrong wheel set
            (``OSL-VER-011``); the flag comes before the requirement because it qualifies it.
    """
    if pin.environment or pin.dist == "usd-core":
        # The entry point creates the worker and repairs shared-file ownership in order.
        return "uv run python tools/deps.py --renderers none"
    pin = machine_pin(pin, cuda)
    arguments = " ".join(shell_quote(part) for part in install_argument(pin))
    flags_parts = list(index_arguments(pin_index(pin, cuda), pin.extra_index))
    flags_parts += ["--torch-backend", torch_cuda_line(cuda)]
    flags_parts += ["--overrides", str(Path(__file__).with_name("overrides.txt"))]
    for name in reinstall:
        flags_parts += ["--reinstall-package", name]
    flags = f" {' '.join(shell_quote(part) for part in flags_parts)}" if flags_parts else ""
    return f"{uv_executable()} pip install --python {shell_quote(sys.executable)}{flags} {arguments}"


def _acquire_command(pin: Pin, *, cuda: str = "") -> str:
    """Return the source-acquisition route for an absent editable checkout.

    Package installation cannot supply a missing source tree. The README records
    which repositories and revision information are required. The cuda argument
    remains accepted for callers; it does not affect source acquisition.
    """
    return source_remedy(pin)
