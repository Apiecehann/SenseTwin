"""The arithmetic between a declared specifier and a version on the machine, split out of `test_pins.py`.

`bounds` has to answer both ends of ``~=`` per PEP 440; a version a check reports has to be labelled by the
side it falls on rather than by string order; and the CUDA line a driver names is the same comparison with a
wheel set in place of a distribution.
"""

from __future__ import annotations

import pytest

from deps.pins import (
    TORCH_CUDA_FLOOR,
    TORCH_CUDA_LINES,
    TORCH_INDEX,
    bounds,
    cuda_floor_met,
    torch_cuda_line,
    torch_index,
)


@pytest.mark.parametrize(
    ("specifier", "lowest", "highest"),
    [
        ("", None, None),
        (">=2.10", "2.10", None),
        (">2.10", "2.10", None),
        ("==1.2.1", "1.2.1", "1.2.1"),
        (">=25.11,<26.0", "25.11", "26.0"),
        (">=3.12,<3.14", "3.12", "3.14"),
        ("~=3.8.0", "3.8.0", "3.9"),
        ("~=3.8.0,>=3.8.0.3", "3.8.0.3", "3.9"),
        (">=0.8", "0.8", None),
        (">=3.8.0.3", "3.8.0.3", None),
    ],
)
def test_the_bounds_are_read_off_the_specifier(specifier: str, lowest: str | None, highest: str | None) -> None:
    """`~=` carries both bounds per PEP 440, which is the one case a reader gets wrong by hand."""
    from packaging.version import Version

    low, high = bounds(specifier)
    assert (None if low is None else str(low)) == lowest
    assert (None if high is None else str(high)) == highest
    if low is not None:
        assert isinstance(low, Version)


def test_an_installed_version_is_labelled_by_the_side_it_falls_on() -> None:
    """This is what separates "too old, install it" from "newer than the stack declares, do not touch it"."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    specifier = "~=3.8.0"
    allowed = SpecifierSet(specifier)
    lowest, highest = bounds(specifier)
    assert str(lowest) == "3.8.0" and str(highest) == "3.9"

    older, newer, inside = Version("3.7.9"), Version("3.11.0"), Version("3.8.4")
    assert not allowed.contains(older) and older < lowest, "3.7.9 is below the floor, so it is simply too old"
    assert not allowed.contains(newer) and newer >= highest, "3.11.0 is above the ceiling, a different finding"
    assert allowed.contains(inside), "3.8.4 is inside, so nothing is reported at all"


def test_a_version_is_never_compared_as_a_string() -> None:
    """The reason `packaging` is a declared dependency: '3.11.0' < '3.9' as text and > it as a version."""
    from packaging.version import Version

    assert not (Version("3.11.0") < Version("3.9"))
    assert "3.11.0" < "3.9"


def test_the_torch_line_is_the_drivers_newest_supported_and_never_below_the_floor() -> None:
    """The declaration names the floor; the line a machine installs from is its driver's answer, not a constant.

    A CUDA line is a *wheel set* and not a tag on one, so this is the difference between what a box can run and what
    the table says. A driver below the floor still gets the floor rather than something older, because nothing older is
    declared: a machine that cannot run the floor is a finding for the checks, not a line to invent here.
    """
    assert torch_cuda_line("13.2") == "cu132", "this box's driver"
    assert torch_cuda_line("12.8") == "cu128", "a 12.8 driver runs 12.8 wheels and not 13.2 ones"
    assert torch_cuda_line("12.9") == "cu128", "a driver between two lines takes the newest line below it"
    assert torch_cuda_line("") == TORCH_CUDA_FLOOR, "a driver that names no version is answered with the floor"
    assert torch_cuda_line(None) == TORCH_CUDA_FLOOR
    assert torch_cuda_line("12.4") == TORCH_CUDA_FLOOR, "below the floor is still the floor"
    assert torch_index("13.2") == "https://download.pytorch.org/whl/cu132"
    assert TORCH_CUDA_LINES[0] == TORCH_CUDA_FLOOR, "the floor is a line this set can install from"
    assert TORCH_INDEX == torch_index(TORCH_CUDA_FLOOR), "the declared index is the floor line's URL"


def test_meeting_the_cuda_floor_is_a_version_comparison_rather_than_a_string_one() -> None:
    """``cu128`` is CUDA **12.8** — the line appends the minor digit to the major — and the floor is 12.8, not 128."""
    assert cuda_floor_met("13.2") is True
    assert cuda_floor_met("12.8") is True
    assert cuda_floor_met("cu132") is True, "a line name is the same question asked in the other shape"
    assert cuda_floor_met("12.6") is False
    assert cuda_floor_met("11.8") is False
    assert cuda_floor_met("") is False, "an absence is not a pass, which is why this is not a truthiness test"
    assert cuda_floor_met(None) is False
