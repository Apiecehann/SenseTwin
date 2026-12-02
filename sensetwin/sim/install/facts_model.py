"""The probe's description: what a box is, what a pin found, and what a run asked for.

The three frozen statements :func:`deps.facts.probe` returns — :class:`Distribution`, :class:`RuntimeFacts` and
:class:`RuntimeProfile` — beside the tables they are read against: the renderer each capability is a fact about, and
the vision ladder :meth:`RuntimeProfile.data_types` reads. It is separate from the probe because a description is
data: nothing here imports the stack, touches the filesystem or reads a clock, and a caller that only has to *name*
a fact — a report, a check, a synthetic fact in a test — pays for no probe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from sensetwin.sim.install.pins import Tier, declared_paths, pins_of_path


#: The renderer a run renders with **unless it names another**, per ``docs/01-dependencies`` section 2. It is the
#: backend every number in this repository was measured with, the one that is *handed* each mount's rays, and the one
#: that produces depth beside colour — so it is the default and not merely one of two.
RENDERER_TYPE: str = "newton_warp"

#: The renderers this framework can *build*, keyed to the pin each is a fact about [-]. Each is real exactly when its
#: pin is, which is why the capability is *earned* here rather than spelled by a task config.
#:
#: ``isaac_rtx`` is the one whose gate is not the same shape as the others', and the difference is the backend's rather
#: than the table's: its runtime is an *application*, so the class resolves on any machine that has the release and
#: draws on none of them until a process is inside it (``deps.app``). A capability is what this *process* provides, so
#: that one is published only where the app is running — the same rule one level down from "an absent package publishes
#: nothing", and what keeps a task's ``requires=("renderer.isaac_rtx",)`` a check rather than a spelling.
#: ``tests/hardware/test_renderers.py`` holds this table equal to the renderers the tier carries.
RENDERER_PINS: Mapping[str, str] = {
    "newton_warp": "isaaclab_newton",
    "ovrtx": "isaaclab_ov",
    "isaac_rtx": "isaacsim",
}

#: What each vision tier asks of that renderer, and the *only* place the ladder is decided: a capability query and a
#: legality check both read it, so they cannot disagree. ``rgbd-segmentation`` is absent on purpose — the Warp tracer
#: publishes no segmentation, and the renderer that did is the one this framework does not carry.
VISION_TIERS: Mapping[str, tuple[str, ...]] = {
    "state": (),
    "rgb": ("rgb",),
    "rgbd": ("rgb", "depth"),
}


@dataclass(frozen=True)
class Distribution:
    """One declared dependency, as this process finds it.

    Attributes:
        dist: Distribution name.
        tier: What breaks without it.
        installed: Whether distribution metadata was found.
        version: The version this process believes, or ``None`` when there is none to believe.
        version_source: ``"metadata"``, ``"module"`` or ``"interpreter"`` — where :attr:`version` came from.
        importable: Whether every import name in the pin resolved.
        import_error: The first import failure, or empty.
        features: Every declared feature, mapped to ``None`` or the reason it did not resolve.
        editable_path: The checkout an editable pin points at, or ``None``.
        editable_present: Whether that checkout exists on disk.
    """

    dist: str
    tier: Tier
    installed: bool
    version: str | None
    version_source: str
    importable: bool
    import_error: str = ""
    features: Mapping[str, str | None] = field(default_factory=dict)
    editable_path: str | None = None
    editable_present: bool = True

    @property
    def present(self) -> bool:
        """Returns whether the package is usable at all: present *and* importable."""
        return self.installed and self.importable

    @property
    def features_missing(self) -> tuple[str, ...]:
        """Returns the declared features that did not resolve."""
        return tuple(sorted(target for target, reason in self.features.items() if reason))

    @property
    def features_ok(self) -> tuple[str, ...]:
        """Returns the declared features that resolved."""
        return tuple(sorted(target for target, reason in self.features.items() if not reason))


@dataclass(frozen=True)
class RuntimeFacts:
    """Everything this process could find out about itself and its machine.

    Attributes:
        python: The interpreter's version, e.g. ``"3.12.14"``.
        executable: The interpreter's path.
        implementation: ``platform.python_implementation()``.
        platform: ``platform.system()``, e.g. ``"Windows"``.
        release: The operating system's release string.
        machine: The processor architecture.
        device: The logical device string the runtime slice names, e.g. ``"cuda:0"``.
        cuda_available: Whether torch can see a CUDA device.
        cuda_version: The CUDA runtime torch was built against, or empty.
        driver_cuda: The CUDA version the machine's NVIDIA driver supports, from ``nvidia-smi``, or empty. Read without
            torch, because it is what names the ``torch`` wheel set an install should pull on a box that has none.
        torch_version: ``torch.__version__``, or empty.
        gpu_name: The first device's name, or empty.
        gpu_total_mib: Its total memory [MiB], or ``0.0``.
        gpu_free_mib: What is free right now [MiB], or ``0.0``.
        compute_capability: ``(major, minor)``, e.g. ``(12, 0)`` for sm_120.
        multi_processor_count: The device's SM count.
        usd: Whether ``pxr`` imports.
        app_root: The standalone Isaac Sim release the ``isaac_sim`` path's application pin was found at, or empty.
            The *path* rather than a boolean because a machine may have several releases, and which one a run starts
            inside is the one thing about the app its version does not say (``deps.app``).
        app_running: Whether this process is inside a Kit application. What turns an app-backed renderer from an
            installed path into a capability this process provides (:func:`capabilities`).
        distributions: One :class:`Distribution` per declared pin, by distribution name.
        deep: Whether the feature and device levels were asked. ``False`` means the device and USD fields are
            *absences rather than answers* — nothing looked at them — which is why :func:`deps.checks.verify` evaluates
            only the codes that need metadata and the filesystem from a shallow probe, and why nothing is published
            from one.
        notes: Facts that are neither a version nor a capability, e.g. an editable checkout that is missing.
        cuda_bindings_version: Installed CUDA Python binding version, used to select the requested extra family.
        usd_exchange_in_runtime: A conflicting second pxr owner installed in the simulation interpreter.
    """

    python: str
    executable: str
    implementation: str
    platform: str
    release: str
    machine: str
    device: str
    cuda_available: bool
    cuda_version: str
    driver_cuda: str
    torch_version: str
    gpu_name: str
    gpu_total_mib: float
    gpu_free_mib: float
    compute_capability: tuple[int, int] | None
    multi_processor_count: int
    usd: bool
    app_root: str
    app_running: bool
    distributions: Mapping[str, Distribution]
    deep: bool
    notes: tuple[str, ...] = ()
    cuda_bindings_version: str = ""
    usd_exchange_in_runtime: bool = False

    def version_of(self, dist: str) -> str | None:
        """Returns an installed version, or ``None``.

        Args:
            dist: Distribution name.

        Returns:
            The version, or ``None`` when the distribution is absent or reports none.
        """
        found = self.distributions.get(dist)
        return None if found is None else found.version

    def missing(self) -> tuple[Distribution, ...]:
        """Returns the declared dependencies that are not usable, worst tier first.

        Returns:
            The absent or unimportable distributions.
        """
        order = {Tier.CORE: 0, Tier.STACK: 1, Tier.CAPABILITY: 2, Tier.TOOL: 3}
        return tuple(
            sorted((d for d in self.distributions.values() if not d.present), key=lambda d: (order[d.tier], d.dist))
        )

    def present_paths(self) -> tuple[str, ...]:
        """Returns the rendering paths this machine has already begun: each path with at least one pin present [-].

        This is what ``--renderers auto`` means, and therefore what a probe answers by default: a path nothing has been
        installed for is not one this machine has chosen, so its pins are neither judged nor reported as missing —
        while a path that is *partly* present counts as begun, which is what makes a half-installed path a finding
        rather than silence. A box with both paths answers ``('ovrtx', 'isaac_sim')``; a box with neither answers
        ``()``, and both are this one rule applied to what is installed (`tests/deps/test_facts.py`). A pin counts as
        present on the same terms it is judged on, which for an application pin means the release directory rather than
        a distribution (``deps.pins.Pin.app``).

        Returns:
            The path names, in declaration order.
        """
        found: list[str] = []
        for path in declared_paths():
            for pin in pins_of_path(path):
                entry = self.distributions.get(pin.dist)
                if entry is not None and entry.present:
                    found.append(path)
                    break
        return tuple(found)

    @property
    def torch_without_cuda(self) -> bool:
        """Returns whether the installed torch is a build with no CUDA runtime, on a machine that has a device.

        ``torch.version.cuda`` is empty for a wheel built for the CPU, and that is the *only* thing it is empty for: a
        CUDA build on a box whose driver is too old still reports the runtime it was compiled against. So this is the
        one fact that separates "the wrong wheel was installed" from "the device cannot be reached", and the two want
        opposite answers — the first is an install, the second is a finding about the machine (``OSL-VER-007``).

        The device is required as well, because a machine with no NVIDIA hardware is a machine a CPU wheel is *right*
        for, and it is judged elsewhere. Measured on this box: an environment built from the declaration's own plan
        reported ``torch 2.14.0+cpu``, ``version.cuda None``, ``cuda_available False`` beside a live RTX 5070.

        Returns:
            Whether a CPU-only torch is installed where a CUDA one is wanted.
        """
        entry = self.distributions.get("torch")
        if entry is None or not entry.installed or self.cuda_version:
            return False
        return bool(self.gpu_name or self.driver_cuda)


@dataclass(frozen=True)
class RuntimeProfile:
    """The runtime slice a run obeys — the choices that turn facts into capabilities.

    Facts are the same on every run of a box; a profile is what a *particular* run asked for, and the two together are
    what decides whether a camera data type is available and how much VRAM the run wants.

    Attributes:
        solver: The physics solver the run resolves to, e.g. ``"newton.mjwarp"``.
        workflow: The environment path, e.g. ``"warp"`` for the warp-first manager environments.
        vision_tier: What the cameras are asked for: ``"state"``, ``"rgb"`` or ``"rgbd"`` — see :data:`VISION_TIERS`.
        visualizers: The viewer backends a run selected.
        device: The logical device, e.g. ``"cuda:0"``.
        seed: The process seed.
        torch_deterministic: Whether the run asked for deterministic algorithms.
        vram_mib: How much device memory the run wants [MiB], or ``None`` when nobody said.
    """

    solver: str = "newton.mjwarp"
    workflow: str = "warp"
    vision_tier: str = "rgbd"
    visualizers: tuple[str, ...] = ()
    device: str = "cuda:0"
    seed: int = 7
    torch_deterministic: bool = False
    vram_mib: float | None = None

    def data_types(self) -> tuple[str, ...]:
        """Returns the camera data types the vision tier asks of the renderer.

        Returns:
            The data types, or ``()`` for a tier this framework does not declare. An empty answer for an unknown tier
            is not a silent pass: :func:`deps.checks.verify` refuses the tier by name, which is `OSL-VER-005`.
        """
        return VISION_TIERS.get(self.vision_tier, ())
