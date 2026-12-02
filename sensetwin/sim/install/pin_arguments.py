"""Turning one declared :class:`~deps.pin_base.Pin` into what a caller acts on.

An install argument, the requirement a check reads, the checkout an editable points at, the wheel index it comes
from, or the two bounds a violation is labelled with. Split from :mod:`deps.pins` so that the arithmetic over a pin
is one file and the table it reads is another; nothing here reads :data:`deps.pins._PINS`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sensetwin.sim.install.pin_base import REPO_ROOT, Pin
from sensetwin.sim.install.pin_cuda import TORCH_INDEX, torch_index


def application_note(pin: Pin) -> str:
    """Returns how a pin whose runtime is an application is acquired, in one sentence.

    **The one spelling of that route**, read by the plan (which refuses to install such a pin), by the remedy a report
    prints and by the command ``tools/deps.py --roots`` prints — for the same reason :func:`pin_index` is the one place
    an index is decided: a machine must not be told to install an application, and must not be told to look for it in
    two different places.

    It is a sentence rather than a command because there is no command: the app is a release a person downloads, and
    what this framework does with it is *point at it* (:data:`Pin.app`) and start inside it (:mod:`deps.app`).

    Args:
        pin: A pin with :attr:`Pin.app` set.

    Returns:
        The sentence, naming the variable and the rendering path it makes usable.
    """
    return (
        f"download a standalone Isaac Sim release and point {pin.app} at it, which is what makes the {pin.path!r} "
        f"rendering path usable: this framework does not install the app (deps.app, docs/01-dependencies §11)"
    )


def requirement_for(pin: Pin) -> str:
    """Returns the requirement string a version check reads, e.g. ``"newton==1.6.0"``.

    Deliberately built from ``dist`` and ``specifier`` and not from ``extras``: an extra says what to *install* and
    says nothing about which version is acceptable, so ``newton[sim]==1.6.0`` checks as ``newton==1.6.0``.

    Args:
        pin: The pin.

    Returns:
        The requirement, or the bare name when the pin declares no range.
    """
    return f"{pin.dist}{pin.specifier}"


def extra_suffix(pin: Pin) -> str:
    """Returns ``"[a,b]"`` for a pin's declared extras, or ``""`` when it declares none.

    Args:
        pin: The pin.

    Returns:
        The suffix, ready to be appended to a distribution name.
    """
    return f"[{','.join(pin.extras)}]" if pin.extras else ""


def install_argument(pin: Pin) -> list[str]:
    """Returns the argument list that installs or upgrades one pin, without the leading ``uv pip install``.

    The extras are part of the name, and on an editable path the same syntax applies — **measured** with uv:
    ``uv pip install -e "<path>[all]"`` resolves the extra's own requirements. That matters for ``isaaclab_newton``,
    whose every requirement is behind ``all``, so an editable install without the extra brings no Newton at all.

    Args:
        pin: The pin.

    Returns:
        Arguments for the installer, e.g. ``["newton[sim]==1.6.0"]`` or ``["-e", "<root>/thrid-party/..."]``.
    """
    if pin.editable:
        return ["-e", f"{editable_path(pin)}{extra_suffix(pin)}"]
    return [f"{pin.dist}{extra_suffix(pin)}{pin.specifier}"]


def pin_index(pin: Pin, cuda: str | None) -> str:
    """Returns the wheel index one pin's own distribution comes from, for a machine whose driver reports `cuda`.

    The declaration's index, except for the pin whose index is a CUDA line: a wheel set is what the *machine* can run,
    so :func:`torch_index` raises the declared floor to the newest line the driver supports and every other pin is
    answered by the declaration itself. **This is the one place that rule lives** — the plan's steps, the remedy a
    report prints and the command ``tools/deps.py --roots`` prints all ask it, so the index a package is fetched from
    cannot differ between the command a machine is told to run and the one it is told to type.

    Args:
        pin: The pin.
        cuda: What the machine's driver reports, e.g. ``"13.2"``, or ``None`` where nothing could name one — which is
            the answer a caller with no machine facts has, and is the declared floor rather than nothing
            (:func:`torch_cuda_line`).

    Returns:
        The index URL, or empty for a pin that comes from the default index.
    """
    return torch_index(cuda) if pin.index == TORCH_INDEX else pin.index


def index_arguments(index: str, extra_index: str = "") -> tuple[str, ...]:
    """Returns the index arguments one resolution needs, in the order an installer reads them.

    **One spelling of two flags, and every reader uses it**: the plan's argv, the remedy a report prints and the summary
    ``--roots`` ends with. The second index and the strategy that joins it travel together, because a package found on
    one index whose requirements are only on the other is a resolution uv refuses by default — so a command that names
    the extra index without the strategy is a command that does not install, and the way to make that impossible is to
    build both from one function. Measured against the vendored installer, which exports
    ``PIP_EXTRA_INDEX_URL=https://pypi.nvidia.com`` and passes the same strategy for the same package.

    Args:
        index: The index the pins' own distributions come from, or empty for the default.
        extra_index: A second index a pin's wheel is on while its requirements are on the first, or empty.

    Returns:
        The arguments, ready to follow ``uv pip install --python <interpreter>``.
    """
    arguments: list[str] = []
    if index:
        arguments += ["--index-url", index]
    if extra_index:
        arguments += ["--extra-index-url", extra_index, "--index-strategy", "unsafe-best-match"]
    return tuple(arguments)


def shell_quote(part: str) -> str:
    """Returns one argument as a shell will read it back: quoted when the characters in it are shell syntax.

    A requirement is full of them. ``h5py>=3.16.0`` pasted into a POSIX shell redirects its own output into a file
    called ``=3.16.0`` and installs whatever ``h5py`` the index has; ``[all]`` is a glob; a path with a space is two
    arguments. Each is a remedy that breaks in the shell it was pasted into, which is worse than no remedy, so a part
    carrying any of ``<>[]`` or a space is quoted. Double quotes are enough for all four, and are what a POSIX shell
    and PowerShell both strip.

    Args:
        part: One argument.

    Returns:
        The argument, quoted if it needs to be.
    """
    return f'"{part}"' if any(character in part for character in "<>[] ") else part


def editable_path(pin: Pin) -> Path:
    """Returns the absolute path of an editable pin's checkout.

    Args:
        pin: The pin.

    Returns:
        The path.

    Raises:
        ValueError: If the pin is not editable.
    """
    if not pin.editable:
        raise ValueError(f"{pin.dist!r} is not an editable pin")
    return REPO_ROOT / pin.editable


def bounds(specifier: str) -> tuple[Any, Any]:
    """Returns the lowest and highest version a specifier allows, either of which may be ``None``.

    Only used to *label* a violation — "too old" and "newer than the stack declares" are different findings with
    different remedies, and a bare "unsatisfied" cannot tell them apart. ``~=`` contributes both bounds, per PEP 440:
    ``~=3.12.0`` means ``>=3.12.0, ==3.12.*``.

    Args:
        specifier: A PEP 440 range, possibly empty.

    Returns:
        ``(lowest, highest)``, with ``None`` where the range is unbounded on that side.
    """
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    lowest: Version | None = None
    highest: Version | None = None
    for one in SpecifierSet(specifier):
        candidate = Version(one.version)
        if one.operator in (">=", ">", "==", "===", "~="):
            lowest = candidate if lowest is None or candidate > lowest else lowest
        if one.operator == "~=":
            release = list(candidate.release)
            # `~=3.12.0` allows 3.12.*, so the ceiling is the next increment of the second-to-last component.
            release[-2] += 1
            ceiling = Version(".".join(str(part) for part in release[:-1]))
            highest = ceiling if highest is None or ceiling > highest else highest
        elif one.operator in ("<=", "<", "==", "==="):
            ceiling = candidate
            highest = ceiling if highest is None or ceiling > highest else highest
    return lowest, highest
