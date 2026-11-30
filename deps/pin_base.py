"""The vocabulary a pin is declared in: the tier, the floor source, the feature and the pin themselves.

Split from :mod:`deps.pins` so that the four sub-tables of the declaration can be written without importing each
other: this module holds only what every entry in the table names — :class:`Pin`, :class:`Feature`, the two enums,
the shorthands for their members, and the constants a range, an extra, an app or an editable path is spelled with.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

#: The repository root, from this file's own location, so an editable target can be named relative to it.
REPO_ROOT: Path = Path(__file__).resolve().parents[1]

#: Where the vendored checkouts live. A pin that is ``editable`` is installed from one of these and *not* from PyPI:
#: ``isaaclab`` on PyPI is a different distribution from this checkout, and installing the PyPI one would replace the
#: warp-first source with something else.
VENDOR = "thrid-party/IsaacLab/source"


class Tier(str, Enum):
    """How much of the framework stops working without this dependency.

    The tier is what decides the severity of a missing package, so it is declared rather than inferred: a missing
    ``rerun-sdk`` costs one recording format, a missing ``torch`` costs everything.
    """

    CORE = "core"
    """Nothing runs without it: the numeric interchange types and the interpreter."""

    STACK = "stack"
    """The simulator itself — the seam, Newton, Warp, USD, MuJoCo. A run is impossible without it."""

    CAPABILITY = "capability"
    """One capability is lost, and the framework says which: an export format, the camera condition, a viewer."""

    TOOL = "tool"
    """Needed to check, build or test the framework rather than to run a task."""


CORE, CAPABILITY, TOOL = Tier.CORE, Tier.CAPABILITY, Tier.TOOL
"""Tier shorthands. Deliberately *not* a shorthand for ``STACK``: :class:`FloorSource` has a member of that name, and
two enums sharing one bare name is a bug that reads as an assignment. Every tier is therefore written out in full."""

TIER_NAMES: tuple[str, ...] = tuple(tier.value for tier in Tier)


class FloorSource(str, Enum):
    """Where a pin's version range comes from — the evidence behind the number."""

    US = "us"
    """A feature this framework uses. The pin names the attribute, so the claim is probeable."""

    STACK = "stack"
    """A requirement the stack already declares, in an installed distribution's metadata or the vendored checkout."""

    DOC = "doc"
    """A requirement this project's own documentation states, because upstream declares none — the cuRobo recipe."""

    ANY = "any"
    """No defensible floor. Only the feature probes gate this package."""


ANY, US, STACK, DOC = FloorSource.ANY, FloorSource.US, FloorSource.STACK, FloorSource.DOC
"""Floor-source shorthands. ``STACK`` here is :class:`FloorSource`'s, which is why :class:`Tier`'s is always spelled
``Tier.STACK`` at every use site: the two names mean the same thing about different things, and a bare ``STACK`` in
the table below would be whichever was bound last."""


@dataclass(frozen=True)
class Feature:
    """One attribute this framework uses, named so it can be resolved instead of assumed.

    A version number is a proxy for "the code we call exists". Where the code is reachable, the proxy is not needed:
    resolving ``warp.spatial_vectorf`` answers the question the ``>=`` was standing in for, and it answers it on a
    box where the distribution's metadata lies (an editable install, a rewritten version, a namespace package).
    """

    module: str
    """Dotted module path to import."""

    attribute: str = ""
    """Dotted attribute path inside that module; empty means "importing the module is the whole of it"."""

    why: str = ""
    """What this framework does with it, in one sentence — the feature the floor stands for."""


@dataclass(frozen=True)
class Pin:
    """One declared dependency.

    Attributes:
        dist: Distribution name, as ``importlib.metadata`` knows it. ``python`` is the one pseudo-pin.
        imports: Import names that must resolve. Provenance, and the reason ``presence`` is not metadata-only.
        specifier: A PEP 440 range, e.g. ``">=2.10"`` or ``"==1.6.0"``. Empty means any version.
        source: Where the range's floor comes from.
        why: The floor's justification, or what the package is for when there is no floor.
        tier: What breaks without it.
        features: Attributes this framework uses, resolved as the real gate.
        extras: Extras to ask for when *this* pin is what gets installed, e.g. ``("all",)`` for ``isaaclab_newton``,
            whose only requirements are behind it. An extra is part of the *name* and not of the version, so
            :func:`requirement_for` deliberately omits it.
        carried: The distribution that already requires this one, or empty when this framework has to name it. This
            is the difference between the whole table and the handful of requirements a person types: a carried pin
            is checked exactly like any other and never installed on its own.
        carried_extra: The carrier's extra under which it declares this pin, or empty for the carrier's own base
            requirements. Kept as its own field because the audit needs both halves before it can read the metadata.
        index: A wheel index to install from, for the pins whose wheels are not on PyPI. A carrier cannot pass one
            down, which is why ``torch`` is a root here although ``isaaclab`` declares it.
        extra_index: A *second* index this pin's install has to consult, or empty. Usually it is where the pin's own
            wheel is while its requirements are on the first — ``isaacsim`` and ``ovrtx`` are the two. **It is also how
            a step that installs an editable reaches a vendor's index**: an editable's own distribution is a path, so
            what the index is for is the wheel its extra requires — ``isaaclab_ov`` asks for ``ovrtx``, whose PyPI
            artefact is a stub that cannot build — and because steps are grouped by this field, the two pins land in
            one invocation and are resolved together. Not a weaker :attr:`index` — the two are the two halves of one
            resolution, which is why both flags travel together (:meth:`_index_flags` in :mod:`deps.checks` is the
            other reader).
        path: The optional rendering path this pin belongs to (``ovrtx``, ``isaac_sim``), or empty for one every
            machine needs. **Not a filesystem path** — :attr:`editable` is that one: a *path* here is a named route
            to one capability, which a machine installs by choice and whose pins are otherwise not judged at all
            (``docs/01-dependencies`` §11).
        app: The environment variable naming a **standalone release** of this application, when the pin's runtime is an
            application rather than a distribution, or empty. A pin with one is present when the release is found at
            that variable's path *or* when the distribution itself is installed, and it is **never installed by this
            framework**: an application is downloaded and pointed at (:func:`application_note`, ``deps.app``,
            ``docs/01-dependencies`` §11). The distinction is not decoration — the bundle this one declares cannot be
            installed beside this stack at all, which is what the pin's own reason measures.
        editable: A repository-relative path to install with ``-e`` instead of a PyPI distribution.
        clone: The repository to clone that checkout from, when the clone root *is* the editable path. Empty where it
            is not: the ``isaaclab*`` checkouts live inside one mono-repo (``thrid-party/IsaacLab``) whose
            ``source/<package>`` layout the vendored installer owns, so the path a pin names is not a path a
            ``git clone`` creates.
        auto: Whether the installer may act on this pin by itself. ``False`` marks a pin whose repair is a judgement
            call — a *downgrade* the stack asks for is never applied silently.
        environment: Empty for the simulation interpreter; "model-converters" for the isolated USD worker.
        metadata_required: Whether an installed distribution's *version* is part of the contract. ``False`` for a
            package whose declared version is decided by the build rather than by the source — the cuRobo checkout's,
            which reports a setuptools_scm placeholder when the build environment lacked that plugin — where the
            module's own ``__version__`` is compared instead.
    """

    dist: str
    imports: tuple[str, ...] = ()
    specifier: str = ""
    source: FloorSource = ANY
    why: str = ""
    tier: Tier = CORE
    features: tuple[Feature, ...] = ()
    extras: tuple[str, ...] = ()
    carried: str = ""
    carried_extra: str = ""
    index: str = ""
    extra_index: str = ""
    path: str = ""
    app: str = ""
    editable: str = ""
    clone: str = ""
    auto: bool = True
    metadata_required: bool = True
    environment: str = ""

    @property
    def floor_name(self) -> str:
        """Returns the distribution name and range as one string, e.g. ``"torch>=2.10"``."""
        return f"{self.dist}{self.specifier}"

    @property
    def optional(self) -> bool:
        """Returns whether this pin belongs to an optional rendering path, and is therefore judged only if chosen."""
        return bool(self.path)

    @property
    def checked_version(self) -> str:
        """Returns where a version comes from for this pin: ``"metadata"``, ``"module"`` or ``"interpreter"``."""
        if self.dist == PYTHON:
            return "interpreter"
        if not self.metadata_required:
            return "module"
        return "metadata"


#: The interpreter's own name in the table. It has no distribution metadata, so :mod:`deps.facts` reads
#: ``platform.python_version()`` for it.
PYTHON = "python"

#: The two rendering paths, as names. Each is a route to RTX that a machine installs by choice, and the two are
#: alternatives rather than layers: ``ovrtx`` is Omniverse RTX as a library and needs no app, ``isaac_sim`` is Isaac Sim
#: itself. A pin tagged with one is judged only when that path is chosen (``docs/01-dependencies`` §11).
PATH_OVRTX: str = "ovrtx"

PATH_ISAAC_SIM: str = "isaac_sim"

APP_ENV: str = "ISAACSIM_PATH"
"""The environment variable that names a standalone release of the application :data:`PATH_ISAAC_SIM` needs [-].

Declared here rather than in :mod:`deps.app`, which is what *reads* it, for the same reason a range is declared here
rather than in the checker: the name is part of the declaration of an application pin (:attr:`Pin.app`), and a machine
that has ever run Isaac Lab's own launcher already has it set — ``ISAACSIM_PATH`` is upstream's name for it, not this
framework's.
"""

#: NVIDIA supplies IsaacLab's base omniverseclient as well as the optional RTX wheels; it is an *extra* index, not the
#: only one: the vendored installer sets exactly this URL as ``PIP_EXTRA_INDEX_URL`` and adds
#: ``--index-strategy unsafe-best-match`` beside it, because a package found on one index whose requirements are only
#: on the other is a resolution uv refuses by default (source/isaaclab/isaaclab/cli/commands/install.py).
NVIDIA_INDEX: str = "https://pypi.nvidia.com"


def _f(module: str, attribute: str, why: str) -> Feature:
    """Shorthand for a feature, so the table below stays readable."""
    return Feature(module=module, attribute=attribute, why=why)
