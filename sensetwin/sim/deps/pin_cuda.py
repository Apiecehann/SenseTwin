"""Which CUDA line this set's ``torch`` wheels come from, and the floor under it.

The one piece of arithmetic in the declaration: a driver's ``13.2`` (or a line's ``cu132``) against
:data:`TORCH_CUDA_FLOOR` and :data:`TORCH_CUDA_LINES`, which decides the wheel index a machine installs from. Split
out of :mod:`deps.pins` because it is the only part of the declaration that reads a fact about the machine rather
than declaring one.
"""

from __future__ import annotations

#: The oldest CUDA line this set accepts, as PyTorch names one. It is also the newest line that serves every machine
#: this framework runs on: Blackwell's sm_120 needs 12.8 or newer, and an older device needs nothing newer. A machine
#: whose driver is below this floor is outside what the declaration supports.
TORCH_CUDA_FLOOR: str = "cu128"

#: The CUDA lines a wheel index exists for, oldest first. A line is not a tag on one wheel set — each carries its own
#: newest torch — so the choice between them is a choice of wheels. Measured by resolving this set's own requirements
#: with ``uv pip compile`` against each index: ``cu128`` tops out at ``torch 2.11.0+cu128`` with
#: ``torchvision 0.26.0+cu128``, and ``cu132`` carries ``2.14.0+cu132`` with ``0.29.0+cu132``.
TORCH_CUDA_LINES: tuple[str, ...] = ("cu128", "cu130", "cu132")

#: The wheel index the ``torch`` pin declares. It is the **floor** line and not the machine's, because a declaration is
#: data that probes nothing: the same table has to read the same on every box, and ``tools/deps.py --roots`` prints it.
#: What turns a machine into a line is :func:`torch_index`. An index is needed at all because a plain ``torch`` install
#: resolves to PyPI's default wheel, which sees no CUDA device.
TORCH_INDEX: str = f"https://download.pytorch.org/whl/{TORCH_CUDA_FLOOR}"


def torch_cuda_line(cuda: str | None = None) -> str:
    """Returns the newest declared CUDA line a machine whose driver supports `cuda` can run.

    Args:
        cuda: What the machine's driver reports, e.g. ``"13.2"``, or ``""``/``None`` when nothing could name one.

    Returns:
        One of :data:`TORCH_CUDA_LINES`. Never below :data:`TORCH_CUDA_FLOOR`: a driver older than the floor still
        gets the floor, because there is nothing older this set supports and a line it cannot run is a finding for
        the checks to report rather than an install to attempt.

    The driver is what decides this rather than the device's architecture — whether a ``+cu132`` wheel loads is a
    question about the driver, not about the name on the card — and an unknown driver is answered with the floor
    rather than with a guess.
    """
    wanted = _cuda_pair(cuda or "")
    chosen = TORCH_CUDA_FLOOR
    if wanted is None:
        return chosen
    for line in TORCH_CUDA_LINES:
        pair = _cuda_pair(line)
        if pair is not None and pair <= wanted:
            chosen = line
    return chosen


def torch_index(cuda: str | None = None) -> str:
    """Returns the wheel index this machine's torch wheels come from: :func:`torch_cuda_line`'s line as a URL.

    Args:
        cuda: What the machine's driver reports, e.g. ``"13.2"``.

    Returns:
        The index URL, never one below :data:`TORCH_INDEX`'s line.
    """
    return f"https://download.pytorch.org/whl/{torch_cuda_line(cuda)}"


def cuda_floor_met(cuda: str | None) -> bool:
    """Whether a CUDA version is at or above :data:`TORCH_CUDA_FLOOR`.

    Args:
        cuda: A CUDA version, e.g. what ``torch.version.cuda`` reports for the installed wheel.

    Returns:
        ``True`` when the version can be compared and meets the floor. ``False`` for a version that names none — an
        *absence* rather than an answer, which is what a caller must not read as a pass.

    This is the question the declared floor exists to be asked: a ``torch`` built against an older CUDA line than the
    floor is a wheel this set does not support, and one it is worth failing over rather than running.
    """
    pair = _cuda_pair(cuda or "")
    floor = _cuda_pair(TORCH_CUDA_FLOOR)
    return pair is not None and floor is not None and pair >= floor


def _cuda_pair(text: str) -> tuple[int, int] | None:
    """Parses a CUDA version in either shape this module meets: a driver's ``13.2``, or a line's ``cu132``.

    Args:
        text: The version or the line name.

    Returns:
        ``(major, minor)``, or ``None`` when the text names no version. ``cu128`` is CUDA **12.8** — the line appends
        the minor digit to the major rather than writing a decimal point — which is why the two shapes are parsed
        apart and not by stripping a prefix.
    """
    cleaned = text.strip().lower()
    if cleaned.startswith("cu"):
        digits = cleaned[2:]
        if not digits.isdigit() or len(digits) < 2:
            return None
        return int(digits[:-1]), int(digits[-1])
    parts = cleaned.split(".")
    if not parts[0].isdigit():
        return None
    minor = parts[1] if len(parts) > 1 and parts[1].isdigit() else "0"
    return int(parts[0]), int(minor)
