"""Declarative manifests of the external asset files this framework needs.

An asset is a *set* of files, not a file. Upstream's robot USDs are thin layers that reference per-link prop USDs and a
material library, so a naive "download ``franka_panda.usda``" yields a robot that spawns as an empty prim. Every
set is therefore declared here in full, with the size each file must have, so a partial or truncated cache is caught
before the simulator starts rather than as a confusing spawn failure.

Asset sources:

* :data:`Provenance.NUCLEUS` — fetched over HTTPS from NVIDIA's public asset bucket. :data:`NUCLEUS_ASSET_ROOT`
  mirrors the cloud root upstream declares in its own app config (``apps/isaaclab.python.kit``, read as a file for the
  URL and never booted); ``tests/assets`` asserts the two agree, so an upstream version bump fails a test instead of
  silently 404-ing at run time.
* :data:`Provenance.HTTPS` — downloaded from a fixed OpenTacBench commit. Cups are self-contained USDC;
  the vase also needs its JPEG texture. Existing sizes and digests identify the exact upstream bytes.
* :data:`Provenance.LOCAL` — copied from a source directory explicitly declared by an asset specification.

This module is **pure stdlib** — no simulator, no ``pxr``, no network at import time. Fetching lives in
:mod:`assets.fetch`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "ASSETS",
    "CUP_COLORS",
    "CUPS",
    "FRANKA",
    "NUCLEUS_ASSET_ROOT",
    "NUCLEUS_ISAACLAB_DIR",
    "VASE",
    "OPENTACBENCH_ASSETS",
    "OPENTACBENCH_COMMIT",
    "AssetFile",
    "AssetSpec",
    "Provenance",
    "get_spec",
    "spec_names",
]

NUCLEUS_ASSET_ROOT: str = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2"
"""Nucleus asset root. Mirrors ``persistent.isaac.asset_root.cloud`` in upstream's ``apps/isaaclab.python.kit`` — read
as a config file for the URL, never booted. ``tests/assets`` asserts the two agree, so an upstream release bump fails
a test instead of 404-ing mid-run."""

NUCLEUS_ISAACLAB_DIR: str = f"{NUCLEUS_ASSET_ROOT}/Isaac/IsaacLab"
"""Where upstream's own assets live (upstream calls this ``ISAACLAB_NUCLEUS_DIR``)."""

OPENTACBENCH_COMMIT: str = "95e3d73f22d20d6d382b35f53b49650c6ae059b7"
"""Reviewed source revision whose cups and vase match the frozen manifest digests."""

OPENTACBENCH_ASSETS: str = (
    f"https://raw.githubusercontent.com/Apiecehann/OpenTacBench/{OPENTACBENCH_COMMIT}/assets"
)
"""Public asset source; downloading individual files does not require cloning the upstream repository."""

CUP_COLORS: tuple[str, ...] = ("yellow", "green", "blue")
"""Cup names, in collection order — the same order the task uses."""


class Provenance(StrEnum):
    """Where an asset's bytes come from."""

    NUCLEUS = "nucleus"
    """Fetched over HTTPS from :data:`NUCLEUS_ASSET_ROOT`."""

    HTTPS = "https"
    """Fetched from a published HTTPS source with sizes and digests declared below."""

    LOCAL = "local"
    """Copied from an explicitly declared local directory."""


@dataclass(frozen=True, slots=True)
class AssetFile:
    """One file of an asset set.

    Attributes:
        relative_path: Path of the file inside the cache and inside the origin, using ``/`` separators.
        size: Exact size in bytes, or ``0`` when not yet frozen.
        sha256: Hex digest, or ``None`` when not yet frozen (size becomes the only check).
    """

    relative_path: str
    size: int = 0
    sha256: str | None = None
    source_url: str | None = None


@dataclass(frozen=True, slots=True)
class AssetSpec:
    """A named set of files that has to be present together.

    Attributes:
        name: Cache name, e.g. ``"franka_panda"``.
        provenance: Where the bytes come from.
        origin: URL prefix (``nucleus`` or ``https``) or source directory (``local``) the relative paths append to.
        files: The files that make up the set.
        root_layers: USD members handed to the simulator; empty for native-model/material-only sets (a set may have several — one
            per cup). Everything else in :attr:`files` is pulled in by these through references.
        note: Why this set exists and what consumes it.
    """

    name: str
    provenance: Provenance
    origin: str
    files: tuple[AssetFile, ...]
    root_layers: tuple[str, ...] = ()
    note: str = ""

    @property
    def total_bytes(self) -> int:
        """Declared total size of the set in bytes."""
        return sum(f.size for f in self.files)

    def url_for(self, file: AssetFile) -> str:
        """Returns the remote source URL of one file.

        Args:
            file: A member of :attr:`files`.

        Returns:
            The absolute URL to fetch.
        """
        return file.source_url or f"{self.origin.rstrip('/')}/{file.relative_path.lstrip('/')}"

    def source_for(self, file: AssetFile) -> str:
        """Returns the local source path of one file (local provenance only).

        Args:
            file: A member of :attr:`files`.

        Returns:
            The absolute path to copy from.
        """
        return f"{self.origin.rstrip('/')}/{file.relative_path.lstrip('/')}"


_FRANKA_FLAT = f"{NUCLEUS_ISAACLAB_DIR}/Robots/FrankaEmika"
"""The flat Panda tree: one root layer over the payloads it references."""

_FRANKA_FILES: tuple[tuple[str, int, str], ...] = (
    ("franka_panda.usda", 2096,
     "eaf27723ba1934d792c6876679eb75491bdff944ad108d4e59734fa07dc65809"),
    ("payloads/base.usda", 51610,
     "17091b4d8e3136901541d497c0c8fe671a3192f5f4763e709193d477fc9618d0"),
    ("payloads/robot.usda", 5328,
     "060bd8bc6f47b6d57ef918d05629af36763998a275c5102bd4aa4540e0fcf15b"),
    ("payloads/instances.usda", 36752,
     "d151d980980479a03818fe6be4ba983a99b9a5482caa6de233d11fd5bd247726"),
    ("payloads/instances_physx_hulls_clean.usda", 68529,
     "50254bc251e240439ae5bcce491c8d84ef5eae6da21d6ff5115b113b368b0a4d"),
    ("payloads/base_flat_primitives.usda", 13052,
     "12d94dbad7b60dfa794d9717f9f82f311911f2b4ba0334ee89bb49168d4ca4e7"),
    ("payloads/base_flat_hulls.usda", 6384,
     "9cfd0feccf60022c9c1fd08c5d2e25035f4196f7ade03c2cecd0fc4bea21f4a2"),
    ("payloads/geometries.usd", 7097437,
     "c64f015a69302f5b277040fc54fc7addedab49c47e67d1b79f374414dd4e991b"),
    ("payloads/materials.usda", 6716,
     "3b87896947047adc23abafac72ccb113b26a32293645db8e755c51f2abe58b9b"),
    ("payloads/Physics/mujoco.usda", 25544,
     "82f363dd872bd8ca88847a76b1daf267fdace4095f6d505f3eb16acf49596f8d"),
    ("payloads/Physics/physics.usda", 29884,
     "0dc38454f02ea14d9ddd2437995fdc7c4a65634443cacdcc2a04e3de25655e00"),
    ("payloads/Physics/physx.usda", 4452,
     "cf5d9c127149518114dcdb84fac18ff89bb4700bb9aabe9e803114e85372f070"),
)
"""Every file of :data:`FRANKA`, as ``(path, size, sha256)``.

**All three physics layers and both flat collider layers are declared, though one run reads one of each.** The
``Physics`` and ``Colliders`` variants are a *config* choice (``robots.franka.FRANKA_SPAWN_VARIANTS``), and a variant
whose layer is absent from the cache composes to an unreadable ``null layer`` rather than a clear cache error, so the
set is declared once for every choice the framework can make and the switch between them stays one line.
"""

FRANKA: AssetSpec = AssetSpec(
    name="franka_panda",
    provenance=Provenance.NUCLEUS,
    origin=_FRANKA_FLAT,
    note=(
        "Franka Panda with the parallel gripper, as upstream ships it today: a 2 KB root layer over a 7.35 MB payload "
        "tree (bodies, instances, the shared geometry library, materials, and one physics layer per backend). The "
        "`Physics: mujoco` layer is the one that carries the gripper's authored mimic constraint — the only mechanism "
        "that moves the passive follower — so that is the variant a Newton consumer selects; the `physx` default "
        "upstream declares is for its PhysX consumers. Its body tree nests each link under the previous one, which is "
        "why a body is addressed by name throughout the framework and never by a fixed path."
    ),
    files=tuple(AssetFile(*row) for row in _FRANKA_FILES),
    root_layers=("franka_panda.usda",),
)

_CUP_SIZES: dict[str, tuple[int, str]] = {
    "yellow": (389781, "29f054b5f503a851d6986f73316fe990d0b91842f655f12a22c9e423f9c3e17f"),
    "green": (389780, "5f1b795f4ef99fb4ba220114f67dd4b3983929c754b22d2f62e8c359c8dfd570"),
    "blue": (389781, "403fd2e810aacb357f46168aff422cd44354fe3d94d2e6bc8f7265bd09176685"),
}

_CUP_DIR = "objects/task_assets/move_cup"
"""The directory the reference project loads cups from (not the older flat ``objects/`` copies)."""

_CUP_LAYER = f"{_CUP_DIR}/cup_{{color}}.usd"

CUPS: AssetSpec = AssetSpec(
    name="cups",
    provenance=Provenance.HTTPS,
    origin=OPENTACBENCH_ASSETS,
    note=(
        "Three 9 cm cups, one per colour, from OpenTacBench. Binary USDC with geometry, collision "
        "and density free, origin at the cup base (up axis Z, meters per unit 1.0), so they spawn at the table "
        "surface. Each carries one render-only `OmniPBR.mdl` reference that nothing here resolves — this stack has no "
        "MDL resolver — which is irrelevant to physics; `tools/asset_closure.py` reports it as a warning, not a "
        "failure. Spawned "
        "only when `cup_spawn_mode='usd'`; the default is a procedural cube proxy that needs no asset."
    ),
    files=tuple(
        AssetFile(_CUP_LAYER.format(color=color), *_CUP_SIZES[color])
        for color in CUP_COLORS
    ),
    root_layers=tuple(_CUP_LAYER.format(color=color) for color in CUP_COLORS),
)

_VASE_DIR = "objects/task_assets/vase_wiping"
"""The directory the reference project's vase lives in, with its albedo beside it."""

_VASE_LAYER = f"{_VASE_DIR}/vase.usda"
_VASE_ALBEDO = f"{_VASE_DIR}/vase_albedo.jpg"

VASE: AssetSpec = AssetSpec(
    name="vase",
    provenance=Provenance.HTTPS,
    origin=OPENTACBENCH_ASSETS,
    note=(
        "A 100 x 170 mm vase with its albedo map, from OpenTacBench: one mesh, one material, one "
        "2048 x 2048 JPEG bound to it as a `UsdUVTexture`, and `primvars:st` on the mesh. It is the one object "
        "declared here whose surface is a **texture** rather than a flat colour, so it is what the appearance tier's "
        "texture draw acts on (`docs/envs/appearance.md`). The mesh layer references nothing outside the cache: the two "
        "files above are the whole set (`tools/asset_closure.py`)."
    ),
    files=(
        AssetFile(_VASE_LAYER, 5898898, "80b68dda8b447a57b34def406be7e6e7a177a9251daabdb6f9d0453c29068150"),
        AssetFile(_VASE_ALBEDO, 1345291, "b8c8d1e2a4bb37f70fd1824d3e3ae25c158ff83eeff56b2b69a5656d5935f2a8"),
    ),
    root_layers=(_VASE_LAYER,),
)

ASSETS: dict[str, AssetSpec] = {spec.name: spec for spec in (FRANKA, CUPS, VASE)}
"""Every declared asset set, keyed by :attr:`AssetSpec.name`."""


from sensetwin.assets.source_sets import reference_specs

ASSETS.update(reference_specs())


def spec_names() -> tuple[str, ...]:
    """Returns the names of every declared asset set, sorted."""
    return tuple(sorted(ASSETS))


def get_spec(name: str) -> AssetSpec:
    """Returns one asset set by name.

    Args:
        name: A name from :func:`spec_names`.

    Returns:
        The asset specification.

    Raises:
        KeyError: If the name is not declared.
    """
    try:
        return ASSETS[name]
    except KeyError as exc:
        raise KeyError(f"unknown asset set {name!r}; declared: {spec_names()}") from exc
