"""What the stack's versions are: the verdict on one installed version, and the CUDA line torch was built for.

OSL-VER-002's two comparisons that are not lookups in the installed metadata: whether an installed version sits inside
its declared range, and whether the CUDA line the torch wheel was built for is at or above the declared floor. Each
answers with the sentence the check reports, and with which side of the range the machine is on.
"""

from __future__ import annotations

from sensetwin.sim.install.facts import RuntimeFacts
from sensetwin.sim.install.pins import TORCH_CUDA_FLOOR, Pin, bounds, cuda_floor_met


def _version_verdict(pin: Pin, version: str | None) -> tuple[str, str]:
    """Classifies a present version against a pin's range.

    Args:
        pin: The pin whose range is the standard.
        version: The version this process reported, or ``None``.

    Returns:
        ``("ok" | "unreadable" | "too_old" | "too_new" | "outside", detail)``.
    """
    if version is None:
        return "unreadable", f"{pin.dist}: no version could be read"
    if not pin.specifier:
        return "ok", ""
    from packaging.specifiers import SpecifierSet
    from packaging.version import InvalidVersion, Version

    try:
        installed = Version(version)
    except InvalidVersion:
        return "unreadable", f"{pin.dist} {version} is not a version this checker can compare"
    if SpecifierSet(pin.specifier).contains(installed):
        return "ok", ""
    lowest, highest = bounds(pin.specifier)
    if lowest is not None and installed < lowest:
        return "too_old", f"{pin.dist} {version} is below {pin.floor_name} — {pin.why}"
    if highest is not None and installed >= highest:
        return "too_new", f"{pin.dist} {version} is newer than {pin.floor_name} — {pin.why}"
    return "outside", f"{pin.dist} {version} is outside {pin.floor_name}"


def _below_cuda_floor(facts: RuntimeFacts) -> str:
    """Returns a sentence when the installed torch is built for an older CUDA line than the declared floor, else empty.

    Args:
        facts: The machine's facts.

    Returns:
        The finding, or empty. The question is only asked when it can be answered: an absent ``torch`` is
        ``OSL-VER-001``'s finding and not this one, and a torch that reports no CUDA runtime says nothing about which
        wheel set it belongs to.

    A CUDA line is not a version, so no ``Pin.specifier`` can express this floor — ``2.14.0+cu132`` and
    ``2.11.0+cu128`` are different wheel sets, not two points on one line. That is why the floor is checked here and
    why the remedy is an install rather than a version range: on a machine whose driver is new enough, the repair is to
    pull the line's wheels rather than to accept an older one.
    """
    entry = facts.distributions.get("torch")
    if entry is None or not entry.installed or not facts.cuda_version:
        return ""
    if cuda_floor_met(facts.cuda_version):
        return ""
    return (
        f"torch {entry.version or '?'} is built against CUDA {facts.cuda_version}, below the declared floor "
        f"{TORCH_CUDA_FLOOR}, which this set needs"
    )
