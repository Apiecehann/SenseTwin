"""The scene's painted object: the asset it points at, and that no scene carries one unless it asks.

The object is the one thing in a manipulation scene whose surface is a **texture map** rather than a flat colour
(`docs/04-hardware` §9), so these are the facts that make it what it is: it spawns through the rigid-body wrapper, the
wrapper adds both schemas the reference layer lacks, and a scene carries it only when a config puts it there.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from assets.registry import franka_usd_path, vase_rigid_usd_path, vase_usd_path
from deps import RigidObjectCfg
from tasks.kit import (
    TABLE_HEIGHT,
    TABLE_SIZE,
    VASE_BODY,
    VASE_POSITION,
    TaskSceneCfg,
    bind_asset_paths,
    vase_object_cfg,
)


def _require_cached_vase() -> None:
    """Skips the test when the vase is not in the local cache."""
    try:
        vase_usd_path()
    except Exception as exc:  # assets.AssetCacheError when the vase is not fetched
        pytest.skip(f"the vase is not in the local cache: {exc}")


def _require_cached_assets() -> None:
    """Skips the test when the robot or the vase is missing: `bind_asset_paths` resolves both."""
    try:
        vase_usd_path()
        franka_usd_path()
    except Exception as exc:  # assets.AssetCacheError when the asset is not fetched
        pytest.skip(f"the scene's assets are not in the local cache: {exc}")


def test_the_painted_object_is_the_wrapped_vase() -> None:
    """The spawn points at the wrapper, not at the cached layer, for the reason the cups' wrapper exists.

    The cached layer carries a material and no ``PhysicsRigidBodyAPI``, and isaaclab's USD-file spawner only *modifies*
    rigid-body properties rather than applying the schema, so the raw layer cannot become a rigid body at all.
    """
    _require_cached_vase()
    cfg = vase_object_cfg()
    assert cfg.prim_path == f"{{ENV_REGEX_NS}}/{VASE_BODY}"
    assert cfg.spawn.usd_path == vase_rigid_usd_path()
    assert cfg.spawn.usd_path != vase_usd_path()
    assert "wrappers" in cfg.spawn.usd_path.replace("\\", "/")
    assert cfg.spawn.physics_material is not None, "the object takes the scene's friction like every other body"


def test_the_wrapper_adds_both_schemas_without_copying_the_geometry() -> None:
    """It must *reference* the cached layer, and it must supply the collider the reference layer does not have.

    Checked as text, which is what a wrapper is. The collision override is not decoration: without it the body has no
    collider, the mass-properties API measures nothing, and the object is a zero-mass body that falls through the table.
    """
    _require_cached_vase()
    wrapper = Path(vase_rigid_usd_path())
    assert wrapper.is_file(), f"{wrapper} is not committed"
    text = wrapper.read_text(encoding="utf-8")
    assert "PhysicsRigidBodyAPI" in text, "the wrapper does not apply the rigid-body schema"
    assert "PhysicsCollisionAPI" in text and "PhysicsMeshCollisionAPI" in text, "the wrapper adds no collider"
    assert "physics:approximation" in text, "a collision mesh needs an approximation to be built from"
    assert "vase.usda" in text and "references = @" in text, "the wrapper must reference the cached layer, not copy it"


def test_no_scene_carries_a_painted_object_unless_it_asks() -> None:
    """Inert as declared: the field is ``None``, so no scene has one and no existing frame or contact moves."""
    assert TaskSceneCfg().vase is None


def test_a_flag_becomes_the_painted_object_when_the_scene_is_bound() -> None:
    """How a config file states the object: it cannot call the function, because the object *is* a cache path.

    The flag is spent at the first moment the cache may be touched, which is also the last moment before the scene is
    built, so a file states ``vase: true`` and carries no path of its own.
    """
    _require_cached_assets()
    asked = TaskSceneCfg()
    asked.vase = True
    bound = bind_asset_paths(asked)
    assert isinstance(bound.vase, RigidObjectCfg), "the flag is spent, not left for the scene to spawn"
    assert bound.vase.spawn.usd_path == vase_rigid_usd_path()
    assert tuple(bound.vase.init_state.pos) == VASE_POSITION, "a flag asks for the default placement"

    off = TaskSceneCfg()
    off.vase = False
    assert bind_asset_paths(off).vase is None, "a scene nobody asked to carry it reads None, not a flag"


def test_a_scene_that_names_its_own_object_keeps_it() -> None:
    """The third thing the field holds, and the one the Python path uses: a config built by hand is left alone."""
    _require_cached_assets()
    scene = TaskSceneCfg()
    scene.vase = vase_object_cfg(position=(0.4, 0.1, TABLE_HEIGHT))
    assert tuple(bind_asset_paths(scene).vase.init_state.pos) == (0.4, 0.1, TABLE_HEIGHT)


def test_the_default_placement_stands_the_object_on_the_table_far_from_the_camera() -> None:
    """The measured placement: on the table, and on the side the scene camera does not look from.

    The camera's mount is at ``(1.62, -1.34, 1.02)``, so ``+y`` is the far side of the table and an object there is in
    the frame without being between the camera and the cups the task is about. Measured over three placements, the far
    side costs 0.066 % of the frame against 0.096 % for the near side (`tests/integration/test_vase_render.py`), and it
    keeps the object out of the sight line.
    """
    x, y, z = VASE_POSITION
    assert z == TABLE_HEIGHT, "the object's origin is at its base, so it stands at the table's own height"
    half_x, half_y = 0.5 * TABLE_SIZE[0], 0.5 * TABLE_SIZE[1]
    assert abs(x - 0.5) < half_x and 0 < y < half_y, f"{VASE_POSITION} is not on the table's far half"
