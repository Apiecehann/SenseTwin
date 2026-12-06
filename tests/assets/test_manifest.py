"""Verify the asset manifests are complete and consistent, without touching the network.

A manifest is a statement about bytes that are *not* in Git, so what is checkable offline is that every declaration
is complete enough to verify a download, and that the two mechanisms reading a set — the cache and the robot's spawn
variants — cannot disagree about which files exist. The cache itself is gitignored, so nothing here requires a fetch.
"""

from __future__ import annotations

import re

import pytest

from sensetwin.assets.manifest import (
    FRANKA,
    NUCLEUS_ASSET_ROOT,
    Provenance,
    get_spec,
    spec_names,
)
from sensetwin.paths import REPO_ROOT
from sensetwin.robots.franka import FRANKA_SPAWN_VARIANTS

REMOTE = (Provenance.NUCLEUS, Provenance.HTTPS)
"""Provenances fetched from a URL, whose bytes therefore have to be pinned to verify what lands in the cache."""

KIT_FILE = REPO_ROOT / "thrid-party/IsaacLab/apps/isaaclab.python.kit"
"""Upstream's app config, read as a file for the URL and never booted."""

CLOUD_KEY = "persistent.isaac.asset_root.cloud"
"""The kit setting :data:`NUCLEUS_ASSET_ROOT` mirrors."""

_SHA256 = re.compile(r"[0-9a-f]{64}")


def _kit_cloud_root() -> str:
    """Returns the asset root upstream's app config declares, for comparison with the manifest."""
    lines = KIT_FILE.read_text(encoding="utf-8").splitlines()
    for line in lines:
        key, _, value = line.partition("=")
        if key.strip() == CLOUD_KEY:
            return value.strip().strip('"')
    raise AssertionError(f"{KIT_FILE} declares no {CLOUD_KEY}")


def test_the_nucleus_root_mirrors_upstreams_app_config() -> None:
    """An upstream asset-release bump has to fail here rather than 404 halfway through a fetch."""
    if not KIT_FILE.is_file():
        pytest.skip(f"{KIT_FILE} is not present")
    assert NUCLEUS_ASSET_ROOT == _kit_cloud_root()


@pytest.mark.parametrize("name", spec_names())
def test_every_remote_file_is_pinned(name: str) -> None:
    """A remote file without a size and a digest is a download nothing can verify."""
    spec = get_spec(name)
    if spec.provenance not in REMOTE:
        pytest.skip(f"{name} has {spec.provenance.value} provenance")
    assert spec.files, f"{name} declares no file"
    for file in spec.files:
        assert file.size > 0, f"{name}/{file.relative_path} declares no size"
        digest = file.sha256 or ""
        assert _SHA256.fullmatch(digest), (
            f"{name}/{file.relative_path} declares no frozen sha256"
        )


@pytest.mark.parametrize("name", spec_names())
def test_every_declared_root_layer_is_a_member(name: str) -> None:
    """A root layer handed to the simulator must be one of the files the set verifies."""
    spec = get_spec(name)
    declared = {file.relative_path for file in spec.files}
    assert len(declared) == len(spec.files), f"{name} declares a path twice"
    for layer in spec.root_layers:
        assert layer in declared, (
            f"{name} hands out {layer!r}, which its file list does not declare"
        )


def _selected_payloads(variants: dict[str, str]) -> set[str]:
    """Returns the payload layers a spawn's variant selection composes.

    The paths are the asset's own layout: the physics layer is named after the ``Physics`` variant, and every
    ``Colliders`` variant but ``gripper_only`` — which adds none — contributes a ``base_flat_<variant>`` layer. This
    is where that layout is stated, so a changed root layer fails here instead of as an unreadable ``null layer``.
    """
    physics = variants["Physics"]
    colliders = variants["Colliders"]
    layers = {f"payloads/Physics/{physics}.usda"}
    if colliders != "gripper_only":
        layers.add(f"payloads/base_flat_{colliders}.usda")
    return layers


def test_the_panda_set_carries_the_layers_its_spawn_variants_select() -> None:
    """The variant switch and the cache have to agree about the files a run reads."""
    declared = {file.relative_path for file in FRANKA.files}
    missing = _selected_payloads(FRANKA_SPAWN_VARIANTS) - declared
    assert not missing, (
        f"the panda spawn selects {FRANKA_SPAWN_VARIANTS} and needs "
        f"{sorted(missing)}, which the franka_panda set does not declare"
    )
