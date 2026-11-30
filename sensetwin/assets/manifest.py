"""Declarative manifests of the external asset files this framework needs.

An asset is a *set* of files, not a file. Upstream's robot USDs are thin layers that reference per-link prop USDs and a
material library, so a naive "download ``panda_instanceable.usd``" yields a robot that spawns as an empty prim. Every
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

NUCLEUS_ASSET_ROOT: str = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0"
"""Nucleus asset root. Mirrors ``persistent.isaac.asset_root.cloud`` in upstream's ``apps/isaaclab.python.kit`` — read
as a config file for the URL, never booted."""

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


_FRANKA_LEGACY = f"{NUCLEUS_ISAACLAB_DIR}/Robots/FrankaEmika/Legacy"

FRANKA: AssetSpec = AssetSpec(
    name="franka_panda",
    provenance=Provenance.NUCLEUS,
    origin=_FRANKA_LEGACY,
    note=(
        "Franka Panda with the parallel gripper — the asset upstream's `FRANKA_PANDA_CFG` points at. The root layer "
        "is 8 KB; the links, fingers and the collision-mesh library it references are the other ~10.1 MB."
    ),
    files=(
        AssetFile("panda_instanceable.usd", 8038, "7f5a0c0aa6760cfbd348e08bc464d4b94341f027f51c2d9e42406ceefcc7787f"),
        AssetFile("Materials/Materials.usd", 4696, "163ad21137370dfa8f8fda6337fa5a84aab3b7dbcdd134c91792239272c33691"),
        AssetFile(
            "Props/instanceable_collision_meshes.usd",
            117851,
            "e2d053fdd789ea000f04c243d2323167038a4aa0883a9e418c92d936c771417e",
        ),
        AssetFile("Props/panda_hand.usd", 686170, "9bead1ccc72d702d333074ae30e5352f4328290e7e64dbf072696f052ba12a90"),
        AssetFile("Props/panda_leftfinger.usd", 67826, "53725ac396c13d8f90960780626c00ef05acdf1d1a6043f7bd7bd879750e6270"),
        AssetFile("Props/panda_link0.usd", 2153139, "4b46e614cf37f745ef5f8212137ac6af06aaef34b3858ae02f2f67d2f2c988a7"),
        AssetFile("Props/panda_link1.usd", 500792, "9f3f8b7d980865d2023ead815fd2faed9727af533959077b5700e28f6242187b"),
        AssetFile("Props/panda_link2.usd", 500827, "f05fd2f8ce2533f06bb6b5bf916a0e8e8b151e5d1f58e270ce5617507590b27e"),
        AssetFile("Props/panda_link3.usd", 866703, "bf5b30913f51811cd7f772651d25ead0f48ed37d994a25c9fbccb38c8479dbf8"),
        AssetFile("Props/panda_link4.usd", 866704, "9dc792ca5a4fc5506cec8b7be83332d121727c0f32e3b133ad5a8478ab6a10e0"),
        AssetFile("Props/panda_link5.usd", 778056, "4b67be8b886c6705455b389ce6be7d710c75187397a8607381f1515c7b1e626c"),
        AssetFile("Props/panda_link6.usd", 2271655, "ca05c47f20b3711dea3a36aa27c70d9047ce8fbdf5945eb2fbdb4069cd76308c"),
        AssetFile("Props/panda_link7.usd", 1253697, "2f18324e59305650cf650d24d37e5bbe04e8f7e781da6e309105f6ec99840e0f"),
        AssetFile("Props/panda_rightfinger.usd", 67865, "c156a8aa36191c5debacb1048fd17a0d6d1939403d936db2235c8fd4ebcec926"),
    ),
    root_layers=("panda_instanceable.usd",),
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
        "texture draw acts on (`docs/04-hardware` §9). The mesh layer references nothing outside the cache: the two "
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
