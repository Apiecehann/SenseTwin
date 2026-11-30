"""The declared dependency set: that every pin is complete, and that the floors it states are the ones it claims.

A declaration is only worth having if it cannot rot silently, so this file checks the *table* rather than the stack:

* every pin is internally consistent — a floor has an author, an ``ANY`` floor has no specifier, an editable pin is
  not also a PyPI target, a capability with no floor still has a feature probe or a reason;
* every feature of a path this machine has begun *resolves* — this is the check that keeps a floor honest. A feature
  that moved, or an attribute that never existed, fails here rather than at a run three modules away, and it is the
  reason the table's ``>=`` numbers are not the whole story. A path nobody chose is not walked: its pins are
  legitimately absent, so their features have nothing to resolve (``docs/01-dependencies`` §11);
* the arithmetic that turns a specifier into a comparison labels a violation the right way round — "too old" and
  "newer than the stack declares" have different remedies, and ``~=`` has to contribute both of its bounds;
* the policy is the one the module documents: no pin has a ceiling this framework invented, and the pins that *do*
  have ceilings carry one the stack's own metadata pins — directly, or derived from a stack pin the way `zarr`'s and
  `usd-exchange`'s are;
* **what is declared and what merely arrives** is checked too, and against installed metadata: the walk follows the
  roots' own requirements, propagating each one's extras, and asserts that every remaining pin falls out of it. A
  carrier that stops declaring a pin — or moves it behind a different extra — has to fail here rather than on the
  machine that has nothing.

The feature check imports the stack, which is what makes it worth having; it is not skipped, because a box without the
stack cannot run this framework at all and the failure message is the useful part.

The cases are split by subject: this file holds the table's own consistency, ``test_pin_bounds.py`` the
arithmetic that turns a specifier into a comparison, ``test_pin_roots.py`` what the roots carry, and
``test_pin_paths.py`` which pins a machine's rendering path makes its own.
"""

from __future__ import annotations

import importlib

import pytest

from deps.pins import (
    NVIDIA_INDEX,
    PYTHON,
    REPO_ROOT,
    TORCH_INDEX,
    Feature,
    FloorSource,
    Pin,
    Tier,
    declared_pins,
    editable_path,
    index_arguments,
    install_argument,
    pin_for,
    pins_by_tier,
    pins_for_paths,
    requirement_for,
)


def _resolve(module_name: str, attribute: str) -> None:
    """Imports ``module_name`` and walks ``attribute``, so a moved symbol fails with the path that moved."""
    from deps import _compat
    _compat.apply()
    module = importlib.import_module(module_name)
    target: object = module
    for part in attribute.split("."):
        assert hasattr(target, part), f"{module_name}.{attribute}: no attribute {part!r}"
        target = getattr(target, part)


def test_the_table_is_not_empty_and_every_name_appears_once() -> None:
    """A duplicate would silently shadow the first, and the second is the one the checker would act on."""
    pins = declared_pins()
    assert len(pins) > 20, "the stack alone is a dozen distributions"
    names = [pin.dist for pin in pins]
    assert len(names) == len(set(names)), f"duplicate pins: {sorted({n for n in names if names.count(n) > 1})}"


def test_every_pin_says_why_it_is_here() -> None:
    """An unexplained entry is one nobody can remove, and the reason is what a reader needs to judge a floor."""
    for pin in declared_pins():
        assert pin.why.strip(), f"{pin.dist} has no reason"
        assert pin.why[0].islower() or pin.why[0].isupper(), f"{pin.dist}'s reason does not start like a sentence"


def test_a_range_always_has_an_author() -> None:
    """A version with no source is a number whose evidence was lost; ``ANY`` is the honest way to say there is none."""
    for pin in declared_pins():
        if pin.specifier:
            assert pin.source is not FloorSource.ANY, f"{pin.dist} declares a range of {pin.specifier!r} with no source"


def test_a_floor_names_the_feature_or_the_declaration_it_came_from() -> None:
    """A floor is only as good as its citation: a feature, a distribution's metadata, or this project's own recipe."""
    for pin in declared_pins():
        if pin.source is FloorSource.US:
            assert pin.features, f"{pin.dist} claims a floor from a feature but names no feature"
        elif pin.source is FloorSource.STACK:
            words = ("declar", "pin", "requires", "require")
            assert any(word in pin.why for word in words), (
                f"{pin.dist} claims a stack floor but its reason does not name what declares it: {pin.why!r}"
            )
        elif pin.source is FloorSource.DOC:
            assert "README" in pin.why or "docs/" in pin.why, (
                f"{pin.dist} claims a documented floor but does not cite the document: {pin.why!r}"
            )


def test_a_package_the_stack_requires_without_a_version_may_declare_no_range() -> None:
    """isaaclab requires ``packaging`` and declares no version for it, so the honest range is none at all."""
    pin = pin_for("packaging")
    assert pin.source is FloorSource.STACK and pin.specifier == ""
    assert pin.features, "no range is defensible here, so the features are the whole of the check"


def test_an_editable_pin_is_installed_from_its_path_and_nowhere_else() -> None:
    """`isaaclab` on PyPI is a different distribution from this checkout, so a path and an index must not both apply."""
    editables = [pin for pin in declared_pins() if pin.editable]
    assert len(editables) == 10, "the nine vendored checkouts plus cuRobo"
    for pin in editables:
        assert not pin.index, f"{pin.dist} is editable and also names a wheel index"
        assert install_argument(pin)[:1] == ["-e"], f"{pin.dist} is editable and is not installed with -e"
        assert editable_path(pin).is_dir(), f"{pin.dist} points at a checkout that is not there"


def test_every_capability_is_gated_by_a_feature_or_by_its_absence_alone() -> None:
    """A capability tier means "one thing is lost"; without a probe there would be nothing to lose it *to*."""
    for pin in pins_by_tier(Tier.CAPABILITY):
        if not pin.features:
            assert pin.dist == "nvidia-cuda-runtime", f"{pin.dist} is a capability with no feature probe"


def test_the_interpreter_is_a_pin_like_any_other() -> None:
    """Python has no distribution metadata, so it is the one pin whose version is read from the interpreter."""
    pin = pin_for(PYTHON)
    assert pin.tier is Tier.CORE
    assert pin.source is FloorSource.STACK, "the floor and the ceiling here are both somebody else's"
    assert pin.checked_version == "interpreter"
    assert "3.12" in pin.specifier and "3.14" in pin.specifier


def test_every_declared_feature_resolves() -> None:
    """The real gate. A floor is a proxy for "the code we call exists"; where the code is reachable, check the code.

    Only the pins of the paths this machine has begun are walked. A path nobody chose is a choice not made *here*, and
    the packages it would have installed are legitimately absent, so there is no feature of it to resolve — the same
    exemption :func:`test_every_import_name_resolves` makes, for the same reason (``docs/01-dependencies`` §11).
    Everything the machine's own paths require is still resolved, so a moved attribute fails here.
    """
    from deps.facts import probe

    failures: list[str] = []
    for pin in pins_for_paths(probe(deep=False).present_paths()):
        if pin.environment:
            from deps.converter_env import probe_environment
            found = probe_environment((pin,), deep=True)[pin.dist]
            if not found["installed"] or not found["importable"] or any(found["features"].values()):
                failures.append(f"{pin.dist}: {found}")
            continue
        for feature in pin.features:
            try:
                _resolve(feature.module, feature.attribute)
            except Exception as exc:  # noqa: BLE001 - the message is the point
                failures.append(f"{pin.dist}: {feature.module}.{feature.attribute}: {type(exc).__name__}: {exc}")
    assert not failures, "declared features that do not resolve:\n  " + "\n  ".join(failures)


def test_every_import_name_resolves() -> None:
    """Presence is checked through an import, so a pin whose import name is wrong would report a missing package.

    The one exemption is a rendering path this machine has not begun: its pins are a choice nobody made here, and a
    package that is legitimately absent has no import to resolve (``docs/01-dependencies`` §11). Everything else —
    including every pin that is installed — is imported, so a typo still fails here.
    """
    from deps.facts import probe

    for pin in pins_for_paths(probe(deep=False).present_paths()):
        if pin.environment:
            from deps.converter_env import probe_environment
            found = probe_environment((pin,), deep=True)[pin.dist]
            assert found["installed"] and found["importable"], found
            continue
        for name in pin.imports:
            importlib.import_module(name)


def test_only_the_interpreter_pin_has_no_import_name() -> None:
    """Every other pin names what proves it is there; the exceptions are the two that prove it some other way.

    ``nvidia-cuda-runtime`` is a *resource* — nothing imports it, and its presence is the distribution's own — and an
    **application** pin is proved by the release directory rather than by an import, because the app's own interpreter
    is the only place its package imports from: importing it here would find a namespace directory in this
    environment's ``site-packages`` at best (``deps.pins.Pin.app``).
    """
    for pin in declared_pins():
        if pin.imports:
            continue
        assert pin.app or pin.dist in (PYTHON, "nvidia-cuda-runtime"), (
            f"{pin.dist} names nothing that proves it is installed"
        )


def test_the_pins_with_a_ceiling_are_the_ones_the_stack_pins() -> None:
    """The policy, as a test: this framework invents no free-floating upper bound.

    A ceiling is the stack's own pin, one *derived* from a stack pin the way ``zarr``'s is — and it is derived rather
    than chosen, which is why each entry below says which stack pin causes it — or, for ``newton`` alone, the version
    this branch deliberately moved to, which is the one ceiling the stack does *not* impose and which
    ``docs/01-dependencies`` §9 states.
    """
    ceilings = {
        pin.dist
        for pin in declared_pins()
        if pin.specifier and ("<" in pin.specifier or "==" in pin.specifier or "~=" in pin.specifier)
    }
    assert ceilings == {
        PYTHON,  # usd-core ships no wheel past 3.13
        "newton",  # the deliberate move; isaaclab_newton still names 1.2.1, and the override is knowingly this table's
        "mujoco",  # newton[sim]: mujoco~=3.12.0
        "mujoco-warp",  # newton[sim]: mujoco-warp~=3.12.0
        "usd-core",  # isaaclab: usd-core>=25.11,<26.0
        "usd-exchange",  # isolated converter runtime: reviewed 2.x API and bundled USD25.05
        "pyarrow",  # isaaclab_visualizers: pyarrow==23.0.1
        "zarr",  # isaaclab: typing_extensions==4.12.2, which zarr 3.2.0's floor on it passes
        "ovrtx",  # isaaclab_ov: ovrtx>=0.3.0,<0.4.0, whose 0.5.0 moved the scene APIs this backend calls to ovstage
        "isaacsim",  # isaaclab: isaacsim[all,extscache]==6.0.1.0, under its `all` and `isaacsim` extras
    }, "a ceiling that is not the stack's is this framework guessing"
    assert "warp-lang" not in ceilings, (
        "newton 1.6.0 sets only a floor on warp-lang; a bound above it would be this framework's own guess"
    )


def test_the_one_value_that_is_neither_a_floor_nor_a_ceiling_is_the_wheel_index() -> None:
    """The torch builds are not on PyPI in a wheel that sees a device, so the pin names a line rather than a version."""
    assert pin_for("torch").index == TORCH_INDEX
    assert "cu128" in TORCH_INDEX, "the declaration names the floor line, which every supported machine can install"
    assert [pin.dist for pin in declared_pins() if pin.index] == ["torch", "torchvision"]


def test_a_second_index_is_stated_where_a_stub_would_otherwise_be_built() -> None:
    """The wheels that are not on PyPI — or are there only as a stub — get the vendor's index named.

    ``--index-url`` *replaces* the index, which is why these are extra ones: what each pin needs is on PyPI and only
    the wheel itself is elsewhere. Measured against the vendored installer, which exports exactly this URL as
    ``PIP_EXTRA_INDEX_URL`` for the same install.

    ``isaaclab_ov`` is the one that is not its own wheel's: it is an editable, so the index is there for the ``ovrtx``
    its ``[ovrtx]`` extra requires. **The flag has to be on both**, because steps are grouped by their index set — with
    it on ``ovrtx`` alone the editable lands in the default-index step, that step resolves ``ovrtx`` from PyPI, and the
    measured result is the stub's build failing the whole step.
    """
    source_packages = {
        "isaaclab", "isaaclab_newton", "isaaclab_physx", "isaaclab_contrib",
        "isaaclab_experimental", "isaaclab_assets", "isaaclab_tasks", "isaaclab_visualizers",
    }
    expected = source_packages | {"isaaclab_ov", "ovrtx", "isaacsim"}
    assert {pin.dist for pin in declared_pins() if pin.extra_index} == expected
    assert all(pin_for(name).extra_index == NVIDIA_INDEX for name in source_packages)
    assert pin_for("ovrtx").extra_index == NVIDIA_INDEX
    assert pin_for("isaaclab_ov").extra_index == NVIDIA_INDEX
    assert pin_for("isaacsim").extra_index == NVIDIA_INDEX
    assert not pin_for("isaacsim").index, "an extra index does not replace the default one"
    assert not pin_for("ovrtx").index, "and this one is second for the same reason"


def test_torchvision_carries_the_torch_index_because_its_own_metadata_pins_torch() -> None:
    """Measured: PyPI's torchvision 0.29.0 requires ``torch==2.14.0``, which cannot stand beside cu128's 2.11.0."""
    assert pin_for("torchvision").index == TORCH_INDEX
    assert pin_for("torchvision").carried == "isaaclab_tasks", "still carried: it is repaired under its own name"


def test_the_newton_pin_installs_the_extra_that_carries_the_solvers() -> None:
    """Plain `newton` installs no solver, so what is installed and what is checked are deliberately different strings."""
    pin = pin_for("newton")
    assert pin.extras == ("sim",)
    assert requirement_for(pin) == "newton==1.6.0", "an extra says what to install, not what version is acceptable"
    assert install_argument(pin) == ["newton[sim]==1.6.0"]


def test_the_one_pin_never_repaired_automatically_is_the_downgrade() -> None:
    """`mujoco` sits between two ranges that cannot both hold: Newton's `~=3.12.0` and the converter's `<3.12`.

    No single version is inside both, so any repair moves the box against one of its two declarers — which is the
    user's call rather than a gap this tool fills.
    """
    assert pin_for("mujoco").auto is False
    assert [pin.dist for pin in declared_pins() if not pin.auto] == ["mujoco"]


def test_an_editable_pin_installs_from_the_vendored_checkout() -> None:
    """The editables are the vendored checkout, not PyPI, and the path is resolved against the repository root."""
    pin = pin_for("isaaclab")
    assert pin.editable == "thrid-party/IsaacLab/source/isaaclab"
    assert editable_path(pin) == REPO_ROOT / "thrid-party" / "IsaacLab" / "source" / "isaaclab"
    assert install_argument(pin) == ["-e", str(editable_path(pin))]
    assert editable_path(pin).is_dir(), "the vendored checkout is the thing an editable pin points at"


def test_a_pin_that_is_not_editable_has_no_path() -> None:
    """Asking a PyPI pin where its checkout is must be an error rather than a path into nowhere."""
    with pytest.raises(ValueError, match="not an editable pin"):
        editable_path(pin_for("torch"))


def test_curobo_is_pinned_by_the_name_its_own_checkout_declares() -> None:
    """The distribution is ``nvidia-curobo``, and the import name is not it.

    This was wrong once: the pin said ``curobo``, which is the *import* name and no distribution at all, so
    ``metadata.version`` raised for a package that is in fact installed — as an editable, with metadata of its own.
    """
    pin = pin_for("nvidia-curobo")
    assert pin.imports == ("curobo",), "the distribution name and the import name are different things here"
    assert pin.metadata_required is False
    assert pin.checked_version == "module", "the declared version is the build's, and the module's own is the source's"
    assert pin.features, "with no usable metadata version, the features are the whole check"
    assert pin.editable == "thrid-party/curobo"
    assert pin.clone == "https://github.com/NVlabs/curobo.git", "and the checkout's acquisition is one line"
    assert (REPO_ROOT / "thrid-party" / "curobo").is_dir()


def test_only_a_checkout_whose_clone_root_is_the_editable_path_states_one() -> None:
    """``clone`` is set where ``git clone <url> <editable>`` is exactly right, and empty where it would be wrong.

    The six ``isaaclab*`` pins name a package directory *inside* a mono-repo, so the repository they need is not the
    path they name and the acquisition belongs to the vendored installer. cuRobo is the one checkout whose root is
    the directory the pin installs, which is why it is the one that can be handed over as a command.
    """
    assert [pin.dist for pin in declared_pins() if pin.clone] == ["nvidia-curobo"]
    for pin in declared_pins():
        if pin.clone:
            assert pin.editable, f"{pin.dist} names a repository with no path to clone it into"
            assert (REPO_ROOT / pin.editable).is_dir(), f"{pin.dist}'s clone target is where its checkout lives"


def test_the_curobo_distribution_name_is_the_one_the_checkout_states() -> None:
    """The claim above, held against the file that makes it: a rename upstream has to fail here, not inside a run."""
    import tomllib

    declared = tomllib.loads((REPO_ROOT / "thrid-party" / "curobo" / "pyproject.toml").read_text(encoding="utf-8"))
    assert declared["project"]["name"] == pin_for("nvidia-curobo").dist
    assert declared["project"]["dynamic"] == ["version"], (
        "the version is dynamic, which is why it is decided by the build environment and why the module's own is read"
    )
    assert "setuptools_scm>=6.2" in declared["build-system"]["requires"], (
        "the plugin the build needs, and the one whose absence writes the placeholder 0.0.0"
    )


def test_an_unknown_distribution_is_refused_by_name() -> None:
    """The remedy for a typo is the list of names, not a KeyError with no context."""
    with pytest.raises(KeyError, match="not a declared dependency"):
        pin_for("torchvisionn")


def test_the_tier_selects_a_partition_of_the_table() -> None:
    """Every pin has exactly one tier, or a severity rule would silently miss one."""
    grouped = [pin.dist for tier in Tier for pin in pins_by_tier(tier)]
    assert sorted(grouped) == sorted(pin.dist for pin in declared_pins())
    assert all(pins_by_tier(tier) for tier in Tier), "an empty tier is one nobody would notice was never checked"


def test_the_two_enums_that_both_have_a_stack_member_stay_reachable() -> None:
    """`Tier.STACK` and `FloorSource.STACK` are both spelled ``stack``; a bare shorthand for either becomes the other.

    This bit once: the module bound ``STACK`` twice, so every ``tier=STACK`` in the table silently became a
    *floor source* and the stack tier came out empty. The check is that a stack pin answers both questions with the
    right enum, which no amount of reading the table would catch.
    """
    for dist in ("warp-lang", "newton", "usd-core"):
        pin = pin_for(dist)
        assert pin.tier is Tier.STACK, f"{dist} is not in the stack tier"
        assert pin.source is FloorSource.STACK, f"{dist} does not cite a stack floor"
    assert len(pins_by_tier(Tier.STACK)) > len(pins_by_tier(Tier.CORE))


def test_a_feature_is_data_and_carries_its_own_reason() -> None:
    """The reason travels with the probe, so a failure message can say what was being relied on."""
    feature = Feature(module="warp", attribute="spatial_vectorf", why="a twist in a kernel signature")
    assert (feature.module, feature.attribute) == ("warp", "spatial_vectorf")
    assert feature.why
    assert Feature("newton").attribute == "", "an empty attribute means importing the module is the whole of it"


def test_the_declaration_does_not_import_the_stack_to_be_read() -> None:
    """`deps` is imported by `tasks`, so reading the table has to cost the standard library and nothing else."""
    import subprocess
    import sys

    program = (
        "import sys; import deps.pins as p; p.declared_pins(); p.declared_features();"
        " loaded = {n.split('.')[0] for n in sys.modules};"
        " bad = loaded & {'torch', 'numpy', 'warp', 'newton', 'pxr', 'packaging', 'isaaclab', 'rerun'};"
        " print(sorted(bad))"
    )
    result = subprocess.run(
        [sys.executable, "-c", program], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True, timeout=120
    )
    assert result.stdout.strip() == "[]", f"reading the pin table imported {result.stdout.strip()}"


def test_the_floor_sources_are_the_ones_the_module_documents() -> None:
    """The enum is the documentation: a source nobody wrote down is a category nobody can audit."""
    assert {source.value for source in FloorSource} == {"us", "stack", "doc", "any"}
    assert {tier.value for tier in Tier} == {"core", "stack", "capability", "tool"}
    assert FloorSource.US is not FloorSource.STACK, "the two enums share a member name; both must stay reachable"


def test_a_pin_is_hashable_and_frozen() -> None:
    """Pins are keys in the report and in the install plan, so they have to be usable as such."""
    pin = pin_for("numpy")
    assert {pin: 1}[pin] == 1
    with pytest.raises(Exception):
        pin.dist = "other"  # type: ignore[misc]
    assert isinstance(declared_pins(), tuple)
    assert isinstance(declared_pins()[0], Pin)


def test_the_index_flags_are_built_once_for_every_reader() -> None:
    """The plan, a printed remedy and ``--roots`` all spell the same two flags, so they are built by one function.

    A command that names an extra index without the strategy that joins it is a command that does not install, and the
    way to make that impossible is to have one place that emits both. Which index a *pin* comes from is not restated
    here: it is asserted through the command a plan builds (``tests/deps/test_installer.py``) and the remedy a report
    prints (``tests/deps/test_checks.py``).
    """
    assert index_arguments("") == ()
    assert index_arguments("https://example.invalid/whl") == ("--index-url", "https://example.invalid/whl")
    assert index_arguments("", "https://pypi.nvidia.com") == (
        "--extra-index-url",
        "https://pypi.nvidia.com",
        "--index-strategy",
        "unsafe-best-match",
    )
