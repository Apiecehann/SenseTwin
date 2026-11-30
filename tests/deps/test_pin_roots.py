"""What the roots carry, split out of `test_pins.py`: the walk from a root's requirements to every pin.

The proof is over *installed* metadata — the roots a machine's rendering paths require, each requirement's
extras propagated — so it is the half of the declaration that cannot be read off the table. The roots and the
metadata reader the two files share live in ``_pin_metadata.py``.
"""

from __future__ import annotations

import pytest

from deps.pins import (
    PYTHON,
    TORCH_INDEX,
    FloorSource,
    Pin,
    carried_pins,
    declared_pins,
    editable_path,
    install_argument,
    pin_for,
    pins_for_paths,
    root_argument,
    root_for,
    roots,
)

from _pin_metadata import _ROOTS, _requires


# --------------------------------------------------------------------------------------------------------------------
# What we declare, and what merely arrives. The claim is that installing the roots brings every other pin, and it is
# held against installed metadata rather than believed: a carrier that stops declaring a pin, or declares it behind a
# different extra, fails here instead of on a machine that has nothing.
# --------------------------------------------------------------------------------------------------------------------


def test_the_roots_are_what_the_table_states() -> None:
    """The minimal set *is* the answer to "what do I install", so it is asserted rather than printed and forgotten.

    Three of the twenty-four are not for every machine: two convert a model file (``.urdf``/``.mjcf``) into USD, and
    ``isaacsim`` is the whole of one rendering path, a package a machine installs only if it chose that path. A root
    here is a distribution this framework names itself
    rather than one it merely arrives with, which is why the converters are roots and ``numpy-stl`` is not.
    """
    assert tuple(pin.dist for pin in roots()) == _ROOTS


def test_zarrs_ceiling_is_isaaclabs_exact_typing_extensions_pin() -> None:
    """`zarr<3.2` is not a claim about zarr: it is isaaclab's own exact pin on a package zarr happens to need.

    This is the shape a stack-imposed ceiling takes when it is *two* distributions away, so it is worth pinning down
    in a test rather than in a sentence: isaaclab requires ``typing_extensions==4.12.2`` exactly, and zarr's floor on
    that package rises past it in 3.2.0 (``>=4.13``) and again in 3.3.0 (``>=4.14``). Measured by resolving 3.4.0 on
    this box, which upgrades ``typing_extensions`` to 4.16.0 and leaves ``pip check`` reporting isaaclab unsatisfied.

    The declaration is read *and* the evidence is read, because the sentence is only true while isaaclab still pins it:
    when upstream relaxes that pin this test fails, which is the moment the ceiling can be lifted.
    """
    pin = pin_for("zarr")
    assert pin.specifier == ">=3.1,<3.2"
    assert pin.source is FloorSource.US, "the floor is the API we call; the ceiling is somebody else's"
    assert pin.carried == "", "nothing declares zarr, so it is a root"

    exact = [line for line in _requires("isaaclab") if line.split(";", 1)[0].strip().startswith("typing_extensions")]
    assert exact, "isaaclab no longer declares typing_extensions, so the ceiling may be lifted"
    assert all(line.split(";", 1)[0].strip() == "typing_extensions==4.12.2" for line in exact), exact
    assert "typing_extensions==4.12.2" in pin.why


def test_the_interpreter_is_not_a_root() -> None:
    """It has no installation to name; a reader who asked what to install would be misled by it."""
    assert PYTHON not in {pin.dist for pin in roots()}
    assert pin_for(PYTHON).carried == ""


def test_every_carried_pin_names_a_declared_carrier_and_reaches_a_root() -> None:
    """A carrier that is not itself declared is a route through nothing, and a cycle is no route at all."""
    named = {pin.dist for pin in roots()}
    declared = {pin.dist for pin in declared_pins()}
    for pin in carried_pins():
        assert pin.carried in declared, f"{pin.dist} is carried by {pin.carried!r}, which is not a declared pin"
        assert root_for(pin).dist in named, f"{pin.dist} does not end at a root"
    assert named | {pin.dist for pin in carried_pins()} | {PYTHON} == declared, "a pin is neither named nor carried"


def test_a_carrier_cycle_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The walk is total over the real table, so the only way it can fail is a cycle — and it says so, not loops."""
    import deps.pins as pins_module

    first = Pin(dist="alpha", carried="beta")
    second = Pin(dist="beta", carried="alpha")
    monkeypatch.setattr(pins_module, "_PINS", (first, second))
    with pytest.raises(ValueError, match="carrier cycle"):
        root_for(first)


def test_the_roots_carry_the_whole_declaration() -> None:
    """The proof, over installed metadata: follow the roots and every other declared pin falls out of the walk.

    This is what makes "declare the roots" safe rather than merely short, and it propagates each requirement's
    *extras*, because that is where the simulator hides: ``isaaclab_newton`` declares nothing whatever except under
    ``all``, whose ``newton[sim]==1.6.0`` is in turn the only thing that declares ``mujoco``. A resolver does this
    walk and pip records the answer nowhere, so doing it here is the only way the declaration can be checked rather
    than trusted.

    The walk is over the roots this machine's paths require, because the proof is over *installed* metadata: a root
    nobody installed (``isaaclab_ov`` on a machine that renders through Isaac Sim) carries its pins on that machine
    never, and asking for the metadata would be asking a question with no answer rather than a finding
    (``docs/01-dependencies`` §11).
    """
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    from deps.facts import probe

    judged = pins_for_paths(probe(deep=False).present_paths())
    on_this_box = {pin.dist for pin in judged}
    reached: dict[str, set[str]] = {}
    for pin in roots():
        if pin.dist not in on_this_box:
            continue
        reached.setdefault(canonicalize_name(pin.dist), set()).update(pin.extras)
    changed = True
    while changed:
        changed = False
        for name in list(reached):
            for line in _requires(name):
                requirement = Requirement(line)
                if requirement.marker is not None and not any(
                    requirement.marker.evaluate({"extra": extra}) for extra in reached[name] | {""}
                ):
                    continue
                dep = canonicalize_name(requirement.name)
                if dep not in reached:
                    reached[dep] = set()
                    changed = True
                before = len(reached[dep])
                reached[dep] |= {canonicalize_name(extra) for extra in requirement.extras}
                if len(reached[dep]) != before:
                    changed = True

    outside = sorted(
        pin.dist for pin in judged if pin.dist != PYTHON and canonicalize_name(pin.dist) not in reached
    )
    assert not outside, f"declared but not carried by any root: {outside}"


def test_a_carried_pin_is_never_installed_under_its_own_name() -> None:
    """The point of a carrier: the stack's requirement is the authority, and a second one here would be weaker."""
    carried = carried_pins()
    assert carried, "the whole split is empty if nothing is carried"
    assert {pin.dist for pin in carried} == {
        "numpy", "scipy", "warp-lang", "newton", "mujoco", "mujoco-warp", "usd-core", "usd-exchange", "pyarrow",
        "rerun-sdk", "torchvision", "imageio", "Pillow", "PyYAML", "viser", "packaging", "pytest", "ovrtx", "matplotlib",
    }


def test_an_editable_root_installs_its_extra() -> None:
    """Measured: ``pip install -e "<path>[all]"`` resolves the extra — and `isaaclab_newton` has nothing outside it."""
    newton_backend = pin_for("isaaclab_newton")
    assert newton_backend.extras == ("all",)
    assert install_argument(newton_backend) == ["-e", f"{editable_path(newton_backend)}[all]"]
    visualizers = pin_for("isaaclab_visualizers")
    assert install_argument(visualizers) == ["-e", f"{editable_path(visualizers)}[all]"]
    assert install_argument(pin_for("isaaclab")) == ["-e", str(editable_path(pin_for("isaaclab")))]
    assert pin_for("isaaclab").extras == (), "only the ones whose requirements live behind an extra ask for one"


def test_the_root_of_a_pin_is_the_thing_its_install_command_names() -> None:
    """`mujoco` is two hops from a root, and the command that brings it is the root's rather than its own."""
    assert root_for(pin_for("mujoco")).dist == "isaaclab_newton"
    assert root_argument(pin_for("mujoco")) == install_argument(pin_for("isaaclab_newton"))
    assert root_for(pin_for("isaaclab")).dist == "isaaclab", "a root is its own root"
    assert root_argument(pin_for("cuda-core")) == install_argument(pin_for("cuda-core")), "a root installs as itself"


def test_torch_is_a_root_because_a_carrier_cannot_pass_an_index_down() -> None:
    """The one pin where "who declares it" and "who must name it" are different questions, and the reason matters."""
    pin = pin_for("torch")
    assert pin.carried == "", "isaaclab declares it, but not the wheel this box needs"
    assert pin.index == TORCH_INDEX
    assert pin in roots()
    assert [other.dist for other in declared_pins() if other.index] == ["torch", "torchvision"]
