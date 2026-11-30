"""The rendering paths of ``docs/01-dependencies`` §11, split out of `test_pins.py`.

A path is the group of pins a machine chose to have, so which pins are judged — and which the installer is
told to install — is a question about the paths rather than about the table: the two declared paths, the flag
value that parses into a choice, and the pin only one path requires.
"""

from __future__ import annotations

import pytest

from deps.pins import (
    PATH_ISAAC_SIM,
    PATH_OVRTX,
    FloorSource,
    Tier,
    declared_paths,
    declared_pins,
    install_argument,
    paths_from,
    pin_for,
    pins_for_paths,
    pins_of_path,
)

from _pin_metadata import _requires


# --------------------------------------------------------------------------------------------------------------------
# The rendering paths (§11): which pins a machine is judged on is a choice, and a path nobody chose is not judged.
# --------------------------------------------------------------------------------------------------------------------


def test_the_two_paths_are_the_two_ways_to_rtx_and_nothing_else_is_optional() -> None:
    """A path is a group of pins a machine has or has not, so every pin either belongs to one or is needed by all."""
    assert declared_paths() == (PATH_OVRTX, PATH_ISAAC_SIM)
    assert [pin.dist for pin in pins_of_path(PATH_OVRTX)] == ["isaaclab_ov", "ovrtx"]
    assert [pin.dist for pin in pins_of_path(PATH_ISAAC_SIM)] == ["isaacsim"]
    optional = sorted(pin.dist for pin in declared_pins() if pin.optional)
    assert optional == ["isaaclab_ov", "isaacsim", "ovrtx"], "the paths cover these three pins and no others"


def test_the_judged_set_is_every_unconditional_pin_plus_the_chosen_paths() -> None:
    """This is the one place the choice becomes a set, so the verifier and the installer cannot read it differently."""
    everything = pins_for_paths(declared_paths())
    assert tuple(pin.dist for pin in everything) == tuple(pin.dist for pin in declared_pins())
    one = pins_for_paths((PATH_ISAAC_SIM,))
    assert [pin.dist for pin in one if pin.optional] == ["isaacsim"]
    assert len(one) == len(declared_pins()) - 2, "the other path's two pins are simply not this machine's"
    assert len(pins_for_paths(())) == len(declared_pins()) - 3, "the Warp tracer alone needs none of them"
    assert pins_for_paths((PATH_ISAAC_SIM, PATH_OVRTX)) == everything, "both paths is every pin, in either order"


def test_a_path_nobody_declares_is_refused_by_name() -> None:
    """A typo is a refusal with the list, and an empty answer would read as "this path needs nothing"."""
    with pytest.raises(ValueError, match="unknown rendering path 'physx'"):
        pins_of_path("physx")
    with pytest.raises(ValueError, match="unknown rendering path 'physx'"):
        pins_for_paths(("ovrtx", "physx"))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("auto", None),
        ("none", ()),
        ("all", (PATH_OVRTX, PATH_ISAAC_SIM)),
        ("ovrtx", (PATH_OVRTX,)),
        ("isaac_sim", (PATH_ISAAC_SIM,)),
        ("isaac_sim,ovrtx", (PATH_OVRTX, PATH_ISAAC_SIM)),
        ("ovrtx,ovrtx", (PATH_OVRTX,)),
        (" ovrtx ", (PATH_OVRTX,)),
    ],
)
def test_the_flag_value_parses_into_a_choice(text: str, expected: tuple[str, ...] | None) -> None:
    """``auto`` is not the empty tuple: one is a question the machine answers and the other a decision already made."""
    assert paths_from(text) == expected


def test_a_flag_value_that_says_nothing_or_says_two_things_is_refused() -> None:
    """A value argparse cannot act on is a usage error, and the message is the whole vocabulary.

    A name that is not a path is refused by ``pins_for_paths`` (the refusal just above, and the usage error the tool
    measures through the flag), so only the two answers that are words and not names are spelled out here.
    """
    with pytest.raises(ValueError, match="no rendering path was named"):
        paths_from(" , ")
    with pytest.raises(ValueError, match="mixes auto/none/all"):
        paths_from("auto,ovrtx")


def test_the_app_pin_is_the_one_isaaclab_declares_because_that_is_what_the_declaration_cites() -> None:
    """The floor is the stack's, so the metadata is read: a relaxed extra upstream has to fail here, not on a box.

    ``isaaclab`` declares the app twice — under its ``all`` and its ``isaacsim`` extras — and this framework reaches
    for neither: the app is named here as the ``isaac_sim`` path's own pin. The version and the extras are still
    upstream's, which is what the exact specifier and the two extras below record.
    """
    pin = pin_for("isaacsim")
    assert (pin.specifier, pin.extras) == ("==6.0.1.0", ("all", "extscache"))
    assert pin.source is FloorSource.STACK and pin.carried == ""
    assert pin.path == PATH_ISAAC_SIM and pin.tier is Tier.STACK
    assert install_argument(pin) == ["isaacsim[all,extscache]==6.0.1.0"]

    declared = {line.split(";", 1)[0].strip() for line in _requires("isaaclab") if "isaacsim" in line}
    assert declared == {"isaacsim[all,extscache]==6.0.1.0"}, declared
    assert "isaaclab" in pin.why and "declares" in pin.why
