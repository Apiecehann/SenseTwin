"""The declared dependency set: every distribution this framework needs, the floor under it, and what sets that floor.

Four things are declared here that nothing else in the repository states, all of them as data rather than as prose:

* **what is required** — one :class:`Pin` per distribution, with the *import names* that prove it is really there. A
  distribution can be installed and not importable (a broken install, a namespace directory, a wheel built for another
  interpreter), so presence is checked through an import and not through metadata alone.
* **the floor, and where it comes from** — :class:`FloorSource` names the evidence. ``US`` is a feature this framework
  uses, named as a resolvable attribute so it can be *probed* rather than believed. ``STACK`` is a requirement the
  installed stack already declares, or one the vendored checkout declares for a sibling package; the pin records that
  as a sentence naming the file, because a number copied by hand is a number that rots silently. ``ANY`` says we can
  defend no floor at all, and then only the feature probe gates the package.
* **the ceiling, when there is one** — deliberately only where the stack imposes it. ``mujoco-warp~=3.12.0`` is
  ``newton[sim]``'s own, ``newton==1.6.0`` is the version this branch moved to (isaaclab_newton still names 1.2.1, and
  that override is the one ceiling the stack does not impose — ``docs/01-dependencies`` §9), ``usd-core<26.0`` is
  isaaclab's, and :data:`TORCH_INDEX` is the wheel index the ``torch`` wheels come from: the **floor** CUDA line, which
  :func:`torch_index` raises to the newest line this machine's driver supports.
* **how it arrives** — :attr:`Pin.carried` names the distribution that already requires it, and
  :attr:`Pin.carried_extra` the extra it is declared under. A *carried* pin is checked exactly like any other and is
  never installed on its own, because the stack's own requirement is a stronger statement than a second one written
  here. This is the whole of "what do we declare, and what merely arrives": **19** roots bring the other **17**, and the
  interpreter is neither — it is the thing everything else is installed into — so the declaration is a reading of the
  stack rather than a fork of it.
* **which of them a machine may decline** — :attr:`Pin.path` names the optional **rendering path** a pin belongs to, and
  a path nobody chose has its pins neither checked, nor installed, nor reported as missing. The two paths are the two
  ways this framework can be given RTX, and they are alternatives rather than layers: a machine chooses one, the other,
  or both (``docs/01-dependencies`` §11). A pin with no path is one every machine needs.

**The version policy is "as new as possible, inside what the stack allows."** There is no free-floating upper bound
anywhere in this table: a package with no declared ceiling installs at whatever the newest release is, and a package
with one is held exactly where the stack's own metadata holds it. The two are not the same policy and the difference is
the whole point — ``mujoco-warp~=3.12.0`` is Newton's own ceiling, while ``warp-lang>=1.17.0`` carries none at all,
because the package that sets that floor sets only a floor and an upper bound here would be this framework's own guess.
So "as new as possible" is evaluated per pin, against that pin's own declaration, and a pin whose declared range is
exact means "as new as the stack permits": ``newton[sim]==1.6.0`` is the version this branch deliberately moved to,
isaaclab_newton's ``1.2.1`` notwithstanding (``docs/01-dependencies`` §9).

The table is a *declaration*, not a snapshot: :mod:`deps.facts` reads what is installed, :mod:`deps.checks` compares the
two, and this module never imports the stack and never touches the filesystem. It is pure data plus the arithmetic that
turns a specifier into a comparison.

Cheapness is a requirement here, not a nicety: :mod:`deps` is imported by ``tasks``, so importing this module must not
import ``packaging``, ``torch`` or anything else outside the standard library. ``packaging`` is imported inside the two
functions that need it, which is the same rule the export writers follow for ``h5py``.
The table itself is four sections, each in a sibling because one file of it would be over the length this repository
allows: :mod:`deps.pins_core`, :mod:`deps.pins_stack`, :mod:`deps.pins_capabilities` and :mod:`deps.pins_tools`,
which :data:`_PINS` below concatenates in that order. The vocabulary they are written in is :mod:`deps.pin_base`,
the CUDA line arithmetic is :mod:`deps.pin_cuda`, and the functions that turn a pin into an install argument or a
path are :mod:`deps.pin_arguments`; every name they define is re-exported here, so this module stays the one import
path for the declaration.
"""

from __future__ import annotations

from collections.abc import Iterable

from deps.pin_arguments import (
    application_note,
    bounds,
    editable_path,
    extra_suffix,
    index_arguments,
    install_argument,
    pin_index,
    requirement_for,
    shell_quote,
)
from deps.pin_base import (
    ANY,
    APP_ENV,
    CAPABILITY,
    CORE,
    DOC,
    NVIDIA_INDEX,
    PATH_ISAAC_SIM,
    PATH_OVRTX,
    PYTHON,
    REPO_ROOT,
    STACK,
    TIER_NAMES,
    TOOL,
    US,
    VENDOR,
    Feature,
    FloorSource,
    Pin,
    Tier,
    _f,
)
from deps.pin_cuda import (
    TORCH_CUDA_FLOOR,
    TORCH_CUDA_LINES,
    TORCH_INDEX,
    _cuda_pair,
    cuda_floor_met,
    torch_cuda_line,
    torch_index,
)
from deps.pins_capabilities import _CAPABILITY_PINS
from deps.pins_core import _CORE_PINS
from deps.pins_stack import _STACK_PINS
from deps.pins_tools import _TOOL_PINS

__all__ = [
    "APP_ENV",
    "FloorSource",
    "Feature",
    "NVIDIA_INDEX",
    "PATH_ISAAC_SIM",
    "PATH_OVRTX",
    "Pin",
    "PYTHON",
    "REPO_ROOT",
    "TIER_NAMES",
    "TORCH_CUDA_FLOOR",
    "TORCH_CUDA_LINES",
    "TORCH_INDEX",
    "Tier",
    "application_note",
    "bounds",
    "carried_pins",
    "cuda_floor_met",
    "declared_features",
    "declared_paths",
    "declared_pins",
    "editable_path",
    "extra_suffix",
    "index_arguments",
    "install_argument",
    "paths_from",
    "pin_for",
    "pin_index",
    "pins_by_tier",
    "pins_for_paths",
    "pins_of_path",
    "requirement_for",
    "root_argument",
    "root_for",
    "roots",
    "shell_quote",
    "torch_cuda_line",
    "torch_index",
]


def declared_pins() -> tuple[Pin, ...]:
    """Returns every declared dependency, in declaration order.

    Returns:
        The pins: core numeric, the stack, then the optional capabilities, then the tools.
    """
    return _PINS


def pin_for(dist: str) -> Pin:
    """Returns the pin for a distribution.

    Args:
        dist: Distribution name, e.g. ``"newton"``.

    Returns:
        The pin.

    Raises:
        KeyError: If the distribution is not declared.
    """
    for pin in _PINS:
        if pin.dist == dist:
            return pin
    raise KeyError(f"{dist!r} is not a declared dependency; declared: {tuple(p.dist for p in _PINS)}")


def pins_by_tier(tier: Tier) -> tuple[Pin, ...]:
    """Returns the pins of one tier.

    Args:
        tier: The tier to select.

    Returns:
        The matching pins, in declaration order.
    """
    return tuple(pin for pin in _PINS if pin.tier is tier)


def declared_paths() -> tuple[str, ...]:
    """Returns the optional rendering paths the table declares, in declaration order.

    Returns:
        The path names, e.g. ``("ovrtx", "isaac_sim")``.
    """
    return tuple(dict.fromkeys(pin.path for pin in _PINS if pin.path))


def pins_of_path(path: str) -> tuple[Pin, ...]:
    """Returns the pins of one path, in declaration order.

    Args:
        path: A path name, one of :func:`declared_paths`.

    Returns:
        That path's pins.

    Raises:
        ValueError: If the name is not a declared path, which is the refusal a caller wants: a path nobody declares is
            a typo, and an empty answer would read as "this path needs nothing".
    """
    found = tuple(pin for pin in _PINS if pin.path == path)
    if not found:
        raise ValueError(
            f"unknown rendering path {path!r}; the declaration has {', '.join(declared_paths())} "
            f"(a pin with no path is one every machine needs)"
        )
    return found


def pins_for_paths(paths: Iterable[str]) -> tuple[Pin, ...]:
    """Returns the pins a machine that chose `paths` is judged on: every unconditional pin, plus those paths'.

    This is the one place the choice becomes a set of pins, so the verifier and the installer cannot disagree about
    what "the path is not chosen" means — for both, it means the path's pins are not looked at at all.

    Args:
        paths: The chosen path names. Empty means every unconditional pin alone, which is a machine that renders with
            the Warp tracer and nothing else.

    Returns:
        The pins, in declaration order.

    Raises:
        ValueError: If a name is not a declared path (:func:`pins_of_path`'s refusal, raised before any is skipped).
    """
    chosen = list(dict.fromkeys(str(path) for path in paths))
    for path in chosen:
        pins_of_path(path)
    return tuple(pin for pin in _PINS if not pin.path or pin.path in chosen)


def paths_from(text: str) -> tuple[str, ...] | None:
    """Returns the paths a ``--renderers``-style value names.

    Args:
        text: A comma-separated list of path names, or one of the three words: ``auto`` (judge every path this machine
            has already begun), ``none`` (judge none) or ``all`` (judge every declared path).

    Returns:
        The names in declaration order, ``()`` for ``none``, or ``None`` for ``auto`` — which is not the same answer as
        the empty tuple: the first is a question the machine answers and the second is a decision already made.

    Raises:
        ValueError: If a name is not a declared path, or the text names no word or path at all.
    """
    words = [part.strip() for part in str(text).split(",") if part.strip()]
    if not words:
        raise ValueError(f"no rendering path was named; name one of {', '.join(declared_paths())}, or auto, none, all")
    folded = [word.lower() for word in words]
    if len(folded) > 1 and any(word in ("auto", "none", "all") for word in folded):
        raise ValueError(f"{text!r} mixes auto/none/all with path names, which are two different answers")
    if folded == ["auto"]:
        return None
    if folded == ["none"]:
        return ()
    if folded == ["all"]:
        return declared_paths()
    # A name is checked by the same call that turns the choice into a pin set, so the two cannot drift.
    return tuple(dict.fromkeys(pin.path for pin in pins_for_paths(words) if pin.path))


def roots() -> tuple[Pin, ...]:
    """Returns the pins this framework has to name itself: the minimal set whose installation brings everything else.

    Everything absent from here is *carried* — some other distribution already requires it — so naming it again would
    only be a second, weaker statement of a requirement the stack already makes. The interpreter is excluded: it is
    not installable, and a reader who asked what to install would be misled by it.

    Returns:
        The roots, in declaration order.
    """
    return tuple(pin for pin in _PINS if not pin.carried and pin.dist != PYTHON)


def carried_pins() -> tuple[Pin, ...]:
    """Returns the pins that arrive with a root rather than being named, in declaration order.

    Returns:
        The carried pins.
    """
    return tuple(pin for pin in _PINS if pin.carried)


def root_for(pin: Pin) -> Pin:
    """Returns the root whose installation brings ``pin``.

    Walks the carrier chain: ``mujoco`` is carried by ``newton``, which is carried by ``isaaclab_newton``, which is a
    root. A root is its own root, so this is total over the table.

    Args:
        pin: Any declared pin.

    Returns:
        The root.

    Raises:
        ValueError: If the carriers form a cycle, which makes the chain unanswerable rather than empty.
    """
    seen = {pin.dist}
    current = pin
    while current.carried:
        current = pin_for(current.carried)
        if current.dist in seen:
            raise ValueError(f"carrier cycle through {current.dist}: {sorted(seen)}")
        seen.add(current.dist)
    return current


def root_argument(pin: Pin) -> list[str]:
    """Returns the argument that installs the root responsible for ``pin``, which may be the pin itself.

    Args:
        pin: Any declared pin.

    Returns:
        Arguments for the installer, for the pin's root rather than for the pin.
    """
    return install_argument(root_for(pin))


#: The declaration. Order is meaningful: the core comes first, then the simulator, then what each optional capability
#: needs, then the checker's own tools.
_PINS: tuple[Pin, ...] = (*_CORE_PINS, *_STACK_PINS, *_CAPABILITY_PINS, *_TOOL_PINS)


def declared_features() -> tuple[tuple[str, Feature], ...]:
    """Returns every declared feature as ``(dist, feature)``, in declaration order.

    The probe iterates this rather than walking the pins itself, so that "which attributes prove this package" has one
    definition and no call site can forget a pin.

    Returns:
        One pair per feature.
    """
    return tuple((pin.dist, feature) for pin in _PINS for feature in pin.features)



# Optional external executable for the 5.1 USD import and Principled material API.
BLENDER_LIQUID_MIN_VERSION = (5, 1, 0)

# Optional external executable, not a Python distribution or default installation.
CLATTER_RELEASE = {
    "version": "0.1.4",
    "source_commit": "79cac6cbe3f7c452ba28b56c7da4a0124ad04806",
    "build_sdk": "8.0.425",
    "url": "https://github.com/alters-mit/clatter/releases/download/0.1.4/clatter_linux.tar.gz",
    "archive_sha256": "a5c8b421bca624a49282a1975ab773b69521840155fd7c18fc63a00a61629510",
    "executable_sha256": "43648e7ee8775a3d7ccfb05f2702c211fd61e211e2814394be05a818d0f1250c",
    "license": "Hippocratic-3.0",
}


# Optional read-only source exports for audio generation; not Python distributions.
AUDIO_SOURCES = {'ObjectFolder': {'url': 'https://github.com/rhgao/ObjectFolder',
                  'commit': '3c6cd8930b2dcbadb6d94dadf2745c956bdcd236',
                  'paths': ['AudioNet_model.py', 'ddsp_torch.py', 'OF_render.py', 'demo', 'README.md', 'LICENSE'],
                  'sha256': {'AudioNet_model.py': '3b3770379f9a2a063199be2215ceea62f684992ea6ce60e224e928b22affbd70',
                             'ddsp_torch.py': 'a7a0a4eaf3b26e1b91f6dfadd3be5281177bc9cdf41daaa235adabac2427de28',
                             'demo/audio_demo_forces.npy': '7367420b416330fda2a014110e8b7741619c9f32aee38261dea9e2f45fce269d',
                             'demo/audio_demo_vertices.npy': '1fac24b47eb5859116ce7d409e88f89124a3b78fbc68db9af0206e1d8ac8b9e1',
                             'demo/model.obj': '69387ff701106e29b7d26ae0b33b532a16a13cae6fd58f1b9c3a12eb39716b5b',
                             'demo/ObjectFile.pth': '593d80908a7cd7be8648af388f148b9e3f2fc701e891e663136607c095190ac7',
                             'demo/touch_demo_gelinfo.npy': '3d699c8dbd789b79684d34c023b16e84427e6d1a4919bbf57b38e07f8e42480e',
                             'demo/touch_demo_vertices.npy': '1fac24b47eb5859116ce7d409e88f89124a3b78fbc68db9af0206e1d8ac8b9e1',
                             'demo/vision_demo.npy': 'adabcfc3a5687ee4b171a6120aa1974a679af89aea2638ffcdb0fd564b7531ac',
                             'LICENSE': 'c3341933bf1db40042f3bb38b4746fc16ea59936cb2c18f65215e8d007ea3048',
                             'OF_render.py': '06ce3e1c21fe52ee0f4a6056fd5a9f61fe7bd5edf35c8d15701c09654ae96380',
                             'README.md': 'e1eb8593cd84e574affec41cb4174317c4fb12b71a46c08510d2ba6933b142fa'}},
 'FluidSound': {'url': 'https://github.com/kangruix/FluidSound',
                'commit': '10c8b0db45ac04038cb8b6ff625b52f169ff60f7',
                'paths': ['CMakeLists.txt', 'Source', 'main.cpp', 'Scenes', 'scripts', 'README.md', 'LICENSE.txt'],
                'sha256': {'CMakeLists.txt': '491195b973d19622eaaa33c4226ee031fa40842d65b6b02dc4a7daeae8c4f475',
                           'LICENSE.txt': 'f3256a226193ed4704d2dd4cd3a2a30884f4624b4ca6abb95ce7fc8d75321bfd',
                           'main.cpp': '1ce8e8fc015814670d20d89b291f640c703a19b9e9457514b48e563f7c03535d',
                           'README.md': 'e493c63a62b35f4516108b0adff62f20f0d3b87c5d14bfd9de48166c5a399a6c',
                           'Scenes/GlassPour/trackedBubInfo.txt': 'c74122e96573e0c7f59f04ec8a7fcae91807aa39f96dcd6f7cd07a8b3948d47b',
                           'scripts/write_wav.py': 'ccb94995e689c09e7e43da60ea83cee81c4b9a769b08bbfeee9a3b6f47cd5d72',
                           'Source/BubbleUtils.cpp': 'e86bf049cb2e197b637d06cf160d57ea6b1d75aef52e49c2e3177e4bcaac9e50',
                           'Source/BubbleUtils.h': '8153000ed18242f2d24358f9d43beee0fb20d80fa2dba3abec802f19b9cf441f',
                           'Source/FluidSound.cpp': '96b51c847ae33249063c0b8a8dc4da79c140903989394446c87da496fd7608cc',
                           'Source/FluidSound.h': '6b2428fa5a4bc37a5f4b21da2e5c41ddcc1387c6a56e46936cf50779eee6679b',
                           'Source/Integrators/Integrators.cpp': 'fb0b5e8fa24edc85314d012253c6dd1ca64fa79daaa3973b410a2c37142080c9',
                           'Source/Integrators.h': 'f21b64b5a72f5a1e54a90576b66f290a41eb9f89bf68e3a54032bcf2a24339f5',
                           'Source/Oscillator.cpp': '9d749b79969ff8e560767037e58edf2c56a37cd66d3dc91a69f9362df0162818',
                           'Source/Oscillator.h': '6b2ab909b042c403a8aa9f51cb68778452b26e5c3e6d2bf56414108dffc09904'}}}
