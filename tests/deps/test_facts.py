"""The probe: what it establishes, what it proves, and what it deliberately does not do.

Three properties are worth a file of their own, because each one is a claim the module makes in prose:

* **the shallow level is free** — ``probe(deep=False)`` imports nothing but the standard library, so a check can ask
  "is it installed" without paying for "does it work". Measured in a subprocess, because the answer is about what a
  *fresh* interpreter loaded;
* **the deep level resolves every declared feature** — the mapping from pin to resolved attribute is populated and
  free of failures, which is the wiring between :mod:`deps.pins` and this module rather than the features themselves;
* **a capability string is earned** — every capability in :func:`deps.facts.capabilities` follows from a fact, and a
  box with no device produces no camera capability at all, however many camera classes resolve. That is what makes a
  task spec's ``requires`` a real check instead of a vocabulary.

The device facts are compared against torch's own numbers rather than against constants, so the file keeps working on a
different card. The deep probe costs seconds, so it is taken once per module by a fixture.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys

import pytest

from deps.facts import (
    RENDERER_PINS,
    RENDERER_TYPE,
    VISION_TIERS,
    RuntimeFacts,
    RuntimeProfile,
    _cuda_version_in,
    capabilities,
    feature_target,
    probe,
    resolve_feature,
)
from deps.install_policy import machine_pin
from deps.pins import (
    PATH_ISAAC_SIM,
    PATH_OVRTX,
    REPO_ROOT,
    Feature,
    Pin,
    Tier,
    declared_features,
    declared_paths,
    declared_pins,
    pin_for,
    pins_for_paths,
    pins_of_path,
)


@pytest.fixture(scope="module")
def facts() -> RuntimeFacts:
    """The deep probe, taken once for the whole file."""
    return probe()


def _probe_with(pins: list[Pin]) -> RuntimeFacts:
    """Probes a synthetic pin table, by pointing the module's own reader at it.

    The probe reads ``declared_pins()`` through a module-level name, so replacing that name is the seam a test needs —
    and it is a seam worth having, because the alternative is a test that can only exercise whatever happens to be
    installed on the box.
    """
    from deps import facts as facts_module

    original = facts_module.declared_pins
    facts_module.declared_pins = lambda: tuple(pins)
    try:
        return facts_module.probe()
    finally:
        facts_module.declared_pins = original


def test_the_probe_finds_this_interpreter_and_its_device(facts: RuntimeFacts) -> None:
    """The headline facts, against the interpreter and torch rather than against constants."""
    import platform

    import torch

    assert facts.python == platform.python_version()
    assert facts.executable == sys.executable
    assert facts.torch_version == torch.__version__
    assert facts.cuda_available == torch.cuda.is_available()
    if facts.cuda_available:
        properties = torch.cuda.get_device_properties(0)
        assert facts.gpu_name == properties.name
        assert facts.gpu_total_mib == pytest.approx(float(properties.total_memory) / (1024.0 * 1024.0))
        assert facts.compute_capability == (properties.major, properties.minor)
        assert facts.multi_processor_count == properties.multi_processor_count
        assert 0.0 <= facts.gpu_free_mib <= facts.gpu_total_mib
        assert facts.cuda_version == torch.version.cuda


def test_every_declared_dependency_is_reported_with_a_version(facts: RuntimeFacts) -> None:
    """A pin the probe forgets is a dependency nothing checks, so the two lists have to agree exactly.

    Every pin is *reported* — the probe walks the whole table, including a rendering path this machine never began —
    while a version and a pass are only owed for the pins the machine's paths require (``docs/01-dependencies`` §11).
    The exemption is deliberately narrow: a pin that is not required here has to be one that is really absent, so a
    package installed and then skipped would still fail.
    """
    selected = tuple(machine_pin(pin, facts.driver_cuda) for pin in declared_pins())
    assert {entry.dist for entry in facts.distributions.values()} == {pin.dist for pin in selected}
    required = {machine_pin(pin, facts.driver_cuda).dist for pin in pins_for_paths(facts.present_paths())}
    for pin in selected:
        entry = facts.distributions[pin.dist]
        assert entry.tier is pin.tier
        if pin.dist not in required:
            assert not entry.present, f"{pin.dist} is excused as not required, but it is installed and importable"
            continue
        assert entry.version is not None, f"{pin.dist} reports no version on a box where it is installed"
        assert entry.present, f"{pin.dist}: {entry.import_error}"


def test_the_deep_probe_resolves_every_declared_feature(facts: RuntimeFacts) -> None:
    """The wiring check: every feature in the table was probed, and every one this machine owes resolved.

    The table is walked whole so that a pin of a path nobody chose is still *probed* — an unprobed pin would be a
    silent hole — while a resolved feature is only owed for the pins this machine's paths require. An absent ``ovrtx``
    on a machine that renders through Isaac Sim is a path not chosen here, not a broken probe
    (``docs/01-dependencies`` §11), and the line above has already refused it a version for that reason.
    """
    required = {machine_pin(pin, facts.driver_cuda).dist for pin in pins_for_paths(facts.present_paths())}
    failures: list[str] = []
    for pin in (machine_pin(item, facts.driver_cuda) for item in declared_pins()):
        entry = facts.distributions[pin.dist]
        assert set(entry.features) == {feature_target(feature) for feature in pin.features}, (
            f"{pin.dist} was not probed for exactly its declared features"
        )
        if pin.dist not in required:
            continue
        failures.extend(f"{pin.dist}: {target}: {reason}" for target, reason in entry.features.items() if reason)
    assert not failures, "declared features that did not resolve:\n  " + "\n  ".join(failures)


def test_a_package_that_is_not_installed_is_reported_without_raising() -> None:
    """A missing dependency is the case this module exists for, so it is exercised with a name that cannot exist."""
    ghost = Pin(dist="definitely-not-installed-by-this-project", imports=("definitely_not_a_module",), tier=Tier.CORE)
    facts = _probe_with([*declared_pins(), ghost])
    entry = facts.distributions[ghost.dist]
    assert entry.installed is False and entry.importable is False
    assert entry.present is False
    assert ghost.dist in {missing.dist for missing in facts.missing()}
    assert facts.missing()[0].dist == ghost.dist, "the worst tier is reported first"
    from deps import facts as facts_module

    assert facts_module.declared_pins() == declared_pins(), "the synthetic table was restored"


def test_a_package_that_is_installed_but_not_importable_is_not_present() -> None:
    """The failure metadata cannot see: an editable install whose module was deleted imports nothing."""
    broken = Pin(dist="pytest", imports=("pytest_there_is_no_such_module",), tier=Tier.TOOL)
    entry = _probe_with([broken]).distributions["pytest"]
    assert entry.installed is True, "the distribution really is installed"
    assert entry.importable is False, "and the import really does fail"
    assert entry.present is False
    assert "ModuleNotFoundError" in entry.import_error


def test_an_editable_pin_names_its_checkout_and_whether_it_is_there(facts: RuntimeFacts) -> None:
    """An editable install is a path on disk, so 'installed' has to mean the path resolves too."""
    entry = facts.distributions["isaaclab"]
    assert entry.editable_path and entry.editable_present
    assert entry.editable_path.replace("\\", "/").endswith("thrid-party/IsaacLab/source/isaaclab")


def test_a_checkout_that_is_missing_becomes_a_note() -> None:
    """The remedy for a missing checkout is 'clone the vendored repository', which starts with saying so."""
    ghost = Pin(dist="isaaclab_ghost", imports=("isaaclab",), tier=Tier.STACK, editable="thrid-party/not-here")
    facts = _probe_with([ghost])
    assert any("checkout is missing" in note for note in facts.notes), facts.notes


def test_the_shallow_probe_imports_no_stack_module() -> None:
    """The claim that makes ``deep=False`` usable: metadata only, no stack.

    Measured in a subprocess, because the question is about what a fresh interpreter loaded — in this process the stack
    is already in ``sys.modules`` and the answer would be meaningless.

    cuRobo may read its version through a lightweight module import. Whether it
    also imports packaging depends on how its source distribution was built; neither
    helper permits an import of the simulation stack.
    """
    program = (
        "import sys, deps.facts as f; facts = f.probe(deep=False);"
        " loaded = sorted({name.split('.')[0] for name in sys.modules});"
        " stack = [n for n in loaded if n in {'torch', 'numpy', 'warp', 'newton', 'pxr', 'isaaclab',"
        " 'rerun', 'mujoco', 'timm', 'torchvision', 'h5py', 'pyarrow', 'zarr', 'imageio', 'PIL', 'yaml',"
        " 'viser'}];"
        " third = [n for n in loaded if n in {'packaging', 'curobo'}];"
        " print('stack=' + ','.join(stack)); print('third=' + ','.join(third));"
        " print('version=' + str(facts.distributions['torch'].version is not None))"
    )
    result = subprocess.run(
        [sys.executable, "-c", program], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True, timeout=300
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert len(lines) == 3, result.stdout
    assert lines[0] == "stack=" and lines[2] == "version=True", result.stdout
    assert lines[1].startswith("third=")
    helpers = set(filter(None, lines[1].removeprefix("third=").split(",")))
    assert helpers <= {"curobo", "packaging"}, result.stdout


def test_the_deep_probe_pays_for_a_warp_runtime_and_the_shallow_one_does_not() -> None:
    """A measured cost, not an assumption: resolving the stack's spawner imports a chain that calls ``wp.init()``.

    ``wp.init()`` creates a CUDA context and a kernel cache, which is why the *machine* facts come from torch, and why
    only the level that has to resolve the stack's own attributes pays for Warp.
    """
    program = (
        "import deps.facts as f, importlib;"
        " f.probe(deep=False);"
        " context = importlib.import_module('warp._src.context');"
        " print('shallow', context.runtime is None);"
        " f.probe(deep=True);"
        " print('deep', context.runtime is not None)"
    )
    result = subprocess.run(
        [sys.executable, "-c", program], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True, timeout=600
    )
    # Warp may print its initialization banner during the deep probe. The contract
    # is the runtime transition, not the logging policy of the installed wheel.
    states = [line for line in result.stdout.splitlines() if line.startswith(("shallow ", "deep "))]
    assert states == ["shallow True", "deep True"], result.stdout


def test_a_feature_that_moved_says_where_it_went() -> None:
    """The failure message is the product: a bare False would send a reader looking in the wrong module."""
    assert resolve_feature(Feature("warp", "spatial_vectorf")) is None
    reason = resolve_feature(Feature("warp", "spatial_vector_that_never_existed"))
    assert reason is not None and "no attribute" in reason
    missing_module = resolve_feature(Feature("warp_there_is_no_such_module", "anything"))
    assert missing_module is not None and "ModuleNotFoundError" in missing_module


def test_a_capability_follows_from_a_fact_rather_than_from_the_stack_being_installed(facts: RuntimeFacts) -> None:
    """Each capability below is emitted only when its prerequisite holds, which is what a spec's ``requires`` means."""
    found = capabilities(facts)
    assert ("usd" in found) == facts.usd
    assert ("cuda" in found) == facts.cuda_available
    assert "newton.mjwarp" in found
    assert "env.warp.manager" in found
    assert "renderer.newton_warp" in found, "the default profile renders with Newton's Warp tracer"
    assert "camera.rgb" in found and "camera.depth" in found


def test_the_vision_ladder_has_three_tiers_and_segmentation_is_not_one_of_them() -> None:
    """The ladder is the single authority for both the capability set and ``OSL-VER-005``.

    Pinned as a decision rather than described: ``isaac_rtx`` was the only renderer that published segmentation, it
    needed a Kit app, and neither it nor the rung it served is part of this framework.
    """
    assert dict(VISION_TIERS) == {"state": (), "rgb": ("rgb",), "rgbd": ("rgb", "depth")}
    assert RENDERER_TYPE == "newton_warp"
    assert RuntimeProfile(vision_tier="state").data_types() == ()
    assert RuntimeProfile().data_types() == ("rgb", "depth")


def test_every_capability_this_box_earns_is_published_and_the_gates_name_declared_pins(facts: RuntimeFacts) -> None:
    """The capabilities nobody was asserting, which is how one went missing.

    Measured: correcting cuRobo's pin to the distribution it really is took the set from **14 to 13**, because the
    gate looked the pin up by a name nothing writes any more. Nothing failed, and a capability that stops being
    published is silent — ``OSL-TASK-004`` simply refuses a task that would have run. So each one is asserted against
    the fact that earns it, and the gates themselves are held to the table: ``usable``/``features_ok`` resolve a name
    through ``pin_for``, which makes an undeclared one a ``KeyError`` here rather than an absence in production.
    """
    found = capabilities(facts)
    assert {"curobo", "planner.cuda", "rerun", "sensor.contact", "newton.hydroelastic"} <= found, sorted(found)
    assert ("rerun" in found) == bool(facts.version_of("rerun-sdk"))
    assert ("planner.cuda" in found) == bool(facts.version_of("cuda-core"))
    assert ("sensor.contact" in found) == bool(facts.version_of("isaaclab_newton"))
    with pytest.raises(KeyError, match="not a declared dependency"):
        pin_for("curobo")


def test_a_model_format_is_a_capability_of_its_converter(facts: RuntimeFacts) -> None:
    """`model.urdf` is not "USD exists": it is the converter that makes the format exist for this stack at all.

    A URDF is a *source* format (docs/03-assets §6), so a task that spawns one depends on a capability rather than on the scene
    machinery — and the capability has to disappear with its converter, or `requires=("model.urdf",)` would be a
    spelling rather than a check. Asserted by un-installing the converter *inside the facts* and looking again.
    """

    def without(*dists: str) -> RuntimeFacts:
        entries = dict(facts.distributions)
        for dist in dists:
            name = pin_for(dist).dist
            entries[name] = dataclasses.replace(entries[name], installed=False)
        return dataclasses.replace(facts, distributions=entries)

    assert {"model.urdf", "model.mjcf"} <= capabilities(facts)
    assert "model.urdf" not in capabilities(without("urdf-usd-converter"))
    assert "model.mjcf" not in capabilities(without("mujoco-usd-converter"))
    assert not {name for name in capabilities(without("urdf-usd-converter", "mujoco-usd-converter")) if name.startswith("model.")}


def test_the_vision_tier_decides_which_camera_capabilities_exist(facts: RuntimeFacts) -> None:
    """A state-only run asks a camera for nothing, so it is told it can have nothing."""
    state = capabilities(facts, RuntimeProfile(vision_tier="state"))
    assert not {name for name in state if name.startswith("camera.")}
    rgb = capabilities(facts, RuntimeProfile(vision_tier="rgb"))
    assert "camera.rgb" in rgb and "camera.depth" not in rgb
    both = capabilities(facts, RuntimeProfile(vision_tier="rgbd"))
    assert {"camera.rgb", "camera.depth"} <= both


def test_a_vision_tier_that_is_not_declared_produces_no_camera_capability(facts: RuntimeFacts) -> None:
    """``rgbd-segmentation`` is not a rung, so a run that asks for it is told it has no camera rather than a lie.

    ``OSL-VER-005`` refuses that profile by name, which is why an empty answer here is safe: the run never reaches a
    scene. What must not happen is the *opposite* — a capability published for a data type nothing can draw.
    """
    asked = capabilities(facts, RuntimeProfile(vision_tier="rgbd-segmentation"))
    assert not {name for name in asked if name.startswith("camera.")}
    assert "renderer.newton_warp" in asked, "the renderer is still the renderer; it is the data type that is not"


def test_a_box_with_no_device_produces_no_renderer_and_no_camera_capability(facts: RuntimeFacts) -> None:
    """The ray tracer reads Newton's model, so the gate is the device and not the presence of a camera class."""
    without = dataclasses.replace(facts, cuda_available=False)
    found = capabilities(without, RuntimeProfile(vision_tier="rgbd"))
    assert "cuda" not in found
    assert not {name for name in found if name.startswith(("camera.", "renderer."))}
    assert ("renderer.newton_warp" in capabilities(facts, RuntimeProfile(vision_tier="rgbd"))) == facts.cuda_available


def test_the_probe_says_which_rendering_paths_this_machine_has_begun(facts: RuntimeFacts) -> None:
    """The default the tool and ``boot`` read: a path with none of its pins present is one nobody chose here.

    The assertion is written from the facts rather than from this box, because the *rule* is the subject: a path counts
    as begun when at least one of its pins is present. On a box that has both the answer is ``('ovrtx', 'isaac_sim')``
    — ``isaaclab_ov`` and ``ovrtx`` are installed, and the second path's app is the standalone release the environment
    names — and on a machine with no release at all it is ``('ovrtx',)``, and this has to hold there too
    (``docs/01-dependencies`` §11). An application pin is present on the same terms it is judged on, which is the
    release directory rather than a distribution (``deps.pins.Pin.app``). A path that is *partly* present still counts,
    which is what keeps a half-installed path a finding rather than silence.
    """
    begun = tuple(
        path
        for path in declared_paths()
        if any(facts.distributions[pin.dist].present for pin in pins_of_path(path))
    )
    assert facts.present_paths() == begun
    if facts.app_root:
        assert PATH_ISAAC_SIM in facts.present_paths(), "a release is a path this machine has begun"
    else:
        assert PATH_ISAAC_SIM not in facts.present_paths(), "no release is named, so that path was never begun"

    # Nothing present at all, and then one pin of the first path put back: a *partly* present path is still begun, which
    # is what keeps a half-installed path a finding rather than silence. The pin is put back from the emptied entry
    # rather than from this box's own, so the staged case is the same one on a machine that never began that path.
    empty = dataclasses.replace(
        facts,
        app_root="",
        distributions={
            name: dataclasses.replace(entry, installed=False, importable=False)
            for name, entry in facts.distributions.items()
        },
    )
    assert empty.present_paths() == (), "a machine with nothing has chosen neither path"
    partial = dataclasses.replace(
        empty,
        distributions={
            **empty.distributions,
            "isaaclab_ov": dataclasses.replace(
                empty.distributions["isaaclab_ov"], installed=True, importable=True
            ),
        },
    )
    assert partial.present_paths() == (PATH_OVRTX,), "isaaclab_ov alone is still the path this machine began"


def test_the_capability_set_names_only_the_renderers_this_tier_can_build(facts: RuntimeFacts) -> None:
    """Every backend the tier carries is in the table, and the app-backed one's gate is the *process*.

    A capability is what a task's ``requires`` is checked against, so a backend whose runtime is an application must not
    be published to a process that is not inside one: ``isaac_rtx``'s class resolves on any machine with the release and
    draws on none of them until an app is running (``deps.app``). The keys are asserted here rather than only in
    ``tests/hardware``, because that file skips on the box this rule is *about*: one that never installed the path whose
    backend ``ovrtx`` names.
    """
    assert set(RENDERER_PINS) == {"newton_warp", "ovrtx", "isaac_rtx"}
    assert RENDERER_PINS["isaac_rtx"] == "isaacsim"
    assert not facts.app_running, "the suite runs outside the app"
    assert "renderer.isaac_rtx" not in capabilities(facts, RuntimeProfile())


def test_the_declared_visualizers_become_capabilities_only_for_the_run_that_chose_them(facts: RuntimeFacts) -> None:
    """A viewer is a run's choice; a task cannot require one, so the capability follows the profile and not the box."""
    assert not {name for name in capabilities(facts) if name.startswith("visualizer.")}
    chosen = capabilities(facts, RuntimeProfile(visualizers=("viser", "rerun")))
    assert {"visualizer.viser", "visualizer.rerun"} <= chosen


def test_the_distribution_carries_the_features_it_did_not_resolve() -> None:
    """A report has to be able to say *which* attribute of a present package is missing."""
    ghost = Pin(
        dist="pytest",
        imports=("pytest",),
        tier=Tier.TOOL,
        features=(Feature("pytest", "approx", "used"), Feature("pytest", "no_such_attribute", "not used")),
    )
    entry = _probe_with([ghost]).distributions["pytest"]
    assert entry.features_ok == ("pytest.approx",)
    assert entry.features_missing == ("pytest.no_such_attribute",)


def test_the_facts_are_frozen_and_serialisable(facts: RuntimeFacts) -> None:
    """Facts are passed to a report and written to a run directory, so they have to be both immutable and plain."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        facts.python = "0.0.0"  # type: ignore[misc]
    payload = {
        "python": facts.python,
        "device": facts.device,
        "versions": {name: entry.version for name, entry in facts.distributions.items()},
    }
    assert json.loads(json.dumps(payload))["python"] == facts.python
    assert isinstance(facts.missing(), tuple)
    assert {dist for dist, _ in declared_features()} <= {pin.dist for pin in declared_pins()}


def test_the_drivers_cuda_version_is_read_without_torch(facts: RuntimeFacts) -> None:
    """The one device fact that cannot come from torch: it names the wheel set an install has to pull.

    A box with no ``torch`` is exactly the box an install is for, so this has to be answerable there — and it is the
    driver's answer to give, because the driver is what decides whether a given CUDA line loads at all. Nothing is
    asserted about the value beyond its shape: a machine with no NVIDIA driver reports nothing, which is a fact too.
    """
    shallow = probe(deep=False)
    assert shallow.driver_cuda == facts.driver_cuda, (
        "the driver is asked independently of torch, which the shallow level skips"
    )
    assert facts.driver_cuda == "" or facts.driver_cuda.replace(".", "").isdigit(), facts.driver_cuda


def test_every_spelling_the_drivers_use_for_their_cuda_line_is_read() -> None:
    """Measured: the wording is the driver's, and reading only the first form silently picked the *floor* wheel set.

    Driver 596.49 writes ``CUDA Version: 13.2``; driver 616.92 writes ``CUDA UMD Version: 13.4`` in its banner and
    ``CUDA Version     : 13.4``, colon apart, in its ``-q`` report. All three are the same fact about the machine, and
    a probe that reads none of them does not fail — it hands the installer a line the machine did not choose.
    """
    banner = "| NVIDIA-SMI 616.92                 KMD Version: 616.92        CUDA UMD Version: 13.4     |"
    assert _cuda_version_in(banner) == "13.4", "this box's driver, whose banner has no 'CUDA Version:'"
    assert _cuda_version_in("| NVIDIA-SMI 596.49  Driver Version: 596.49  CUDA Version: 13.2 |") == "13.2"
    assert _cuda_version_in("CUDA Version                                           : 13.4") == "13.4"
    assert _cuda_version_in("CUDA Version: N/A") == "", "a driver that names no line is not a driver that names one"
    assert _cuda_version_in("KMD Version: 616.92") == ""
    assert _cuda_version_in("") == ""
