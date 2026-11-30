"""The cups' and the table's contact material, at the config level.

**Why this file exists.** The grasp's friction spent two rounds being wrong for a reason no config-level test could
see, and one that a *scene-level* check only catches if it knows to look: Newton's `ModelBuilder.ShapeConfig.mu`
defaults to **1.0**, and `SimulationCfg.physics_material` — the field the reference task uses to set friction, and the
one this task originally relied on — is **never read on the Newton path**. So a `RigidBodyMaterialCfg` that is present
in the config but not *bound to a shape* is indistinguishable from no material at all, and a friction value of 1.0 is
indistinguishable from the default.

These tests pin the two things that make the difference observable without building a scene:

* friction reaches the solver only through a material **bound to the shapes**, so every cup and the table must carry
  one, and it must sit alongside the mass properties rather than replacing them;
* the configured value must **differ from Newton's default**, because a value equal to it is a no-op that a null
  experimental result will happily confirm.

`tests/integration/test_move_cup_runs.py` closes the loop by reading the friction off the built model, which is the only
way to see whether any of this reached the physics.

**A second subject lives here: the reference cup's own layer.** It declares collision APIs but no ``PhysicsRigidBodyAPI``
anywhere, and isaaclab's USD-file spawner only *modifies* rigid-body properties — ``modify_rigid_body_properties``
returns ``False`` without applying the schema, where the shape spawners call the ``define_`` variant that applies it. So
the cached layer cannot become a rigid body at all, and the task spawns it through a committed wrapper layer that adds
the missing schema. That is a config-level fact and it is pinned at this level; ``tools/diag_cup.py`` composes the
wrapper in a stage and spawns it in a simulator, which is where the measurement belongs.
"""

from __future__ import annotations

import math

import pytest

from deps import RigidBodyMaterialCfg
from tasks.move_cup.assets import (
    CONTACT_FRICTION,
    CUBE_COLOUR,
    CUP_ASSET_NAMES,
    CUP_DENSITY,
    CUP_HEIGHT,
    CUP_RADIUS,
    REFERENCE_CUP_HEIGHT,
    REFERENCE_CUP_RIM_RADIUS,
    CupSpawnMode,
    MoveCupSceneCfg,
    build_cup_objects,
    contact_material,
)

NEWTON_DEFAULT_MU = 1.0
"""Newton's `ModelBuilder.ShapeConfig.mu` default [-]. Read from ``newton/_src/sim/builder.py``."""


def test_friction_differs_from_the_newton_default():
    """A friction equal to Newton's default is silently a no-op, which is how this was missed twice."""
    assert CONTACT_FRICTION != NEWTON_DEFAULT_MU
    assert CONTACT_FRICTION > NEWTON_DEFAULT_MU, (
        "lowering friction below Newton's default cannot hold a cup; the grasp needs it raised"
    )


def test_the_material_sets_both_friction_coefficients():
    """Static and dynamic are set together, so the cup neither slides nor creeps under the jaws."""
    material = contact_material()
    assert isinstance(material, RigidBodyMaterialCfg)
    assert material.static_friction == CONTACT_FRICTION
    assert material.dynamic_friction == CONTACT_FRICTION


def test_the_material_carries_no_density():
    """Newton prefers a bound material's density over the shape's, so a density field here would rewrite the cup's mass.

    The cups declare their mass through ``MassPropertiesCfg(density=CUP_DENSITY)``; this is what keeps the two from
    disagreeing.
    """
    assert not hasattr(contact_material(), "density")


def test_every_cup_binds_the_material_alongside_its_mass():
    """Each cup's spawn carries the material *and* keeps the mass-properties API that sets its density."""
    for name, cfg in build_cup_objects(CupSpawnMode.PROXY).items():
        material = cfg.spawn.physics_material
        assert material is not None, f"{name} binds no physics material, so it would run at Newton's default friction"
        assert material.dynamic_friction == CONTACT_FRICTION
        assert cfg.spawn.mass_props is not None, f"{name} lost its mass properties to the material"
        assert cfg.spawn.mass_props.density == CUP_DENSITY


def test_the_usd_cup_path_binds_the_same_material():
    """The two spawn modes must not disagree about friction, or the task changes physics with an asset flag.

    Checked through the config the USD branch builds when the cache is present; the asset path itself is Module 03's
    business and is covered by the cache tests.
    """
    _require_cached_cups()
    cfg = build_cup_objects(CupSpawnMode.USD)["cup_yellow"]
    assert cfg.spawn.physics_material.dynamic_friction == CONTACT_FRICTION


def test_the_table_binds_the_material():
    """Cup-on-table sliding and creep are the same contact problem as jaw-on-cup."""
    table = MoveCupSceneCfg().table
    assert table.spawn.physics_material is not None
    assert table.spawn.physics_material.dynamic_friction == CONTACT_FRICTION
    assert table.spawn.rigid_props.kinematic_enabled is True, "the table is a fixture, not a free body"


def test_the_cube_carries_the_paint_and_nothing_else_moves():
    """The cube is painted through its spawner, and the paint is the only field it adds.

    The physics material is checked beside the paint on purpose: a colour that arrived with a different material, or a
    material that replaced the friction one, would move a contact number the task's grasp arguments are built on.
    """
    from deps import ColouredCuboidCfg

    for name, cfg in build_cup_objects(CupSpawnMode.CUBE).items():
        assert isinstance(cfg.spawn, ColouredCuboidCfg), f"{name} spawns through {type(cfg.spawn).__name__}"
        assert cfg.spawn.display_color == CUBE_COLOUR
        assert cfg.spawn.visual_material is None, "a bound material would hide the displayColor this renderer reads"
        assert cfg.spawn.physics_material is not None
        assert cfg.spawn.physics_material.dynamic_friction == CONTACT_FRICTION
        assert cfg.spawn.mass_props.density == CUP_DENSITY


def test_only_the_cube_is_painted():
    """The paint belongs to the object this task ships, not to the tier: the other two modes keep their own assets."""
    for mode in (CupSpawnMode.PROXY, CupSpawnMode.USD):
        cfg = build_cup_objects(mode)["cup_yellow"]
        assert getattr(cfg.spawn, "display_color", None) is None, f"{mode} is painted, which nothing asked for"


def test_the_paint_is_a_brown():
    """The colour has to be the one that was asked for: warm, and darker in blue than in green than in red."""
    red, green, blue = CUBE_COLOUR
    assert red > green > blue, f"{CUBE_COLOUR} is not a brown"
    assert 0.0 < blue and green < red < 1.0


def test_the_scene_declares_every_cup():
    """A guard on the fixture itself: the three cups come from the same builder the tests above walk."""
    scene = MoveCupSceneCfg()
    for name in CUP_ASSET_NAMES:
        assert getattr(scene, name).spawn.physics_material is not None


def _require_cached_cups():
    """Skips the test when the reference cups are not in the local cache."""
    import assets.registry

    try:
        assets.registry.cup_usd_path("yellow")
    except Exception as exc:  # assets.AssetCacheError when the cups are not fetched
        import pytest

        pytest.skip(f"the USD cups are not in the local cache: {exc}")


def test_the_usd_cup_spawns_through_the_rigid_body_wrapper():
    """The spawn points at the wrapper, not at the cached layer, because the cached layer cannot be a rigid body.

    Spawning the cached layer directly fails at asset initialisation with ``Expected exactly one RigidBodyAPI prim ...
    found 0``, which is a confusing way to describe "your asset is missing a schema nobody told you about".
    """
    import assets.registry

    _require_cached_cups()
    spawn = build_cup_objects(CupSpawnMode.USD)["cup_yellow"].spawn
    assert spawn.usd_path == assets.registry.cup_rigid_usd_path("yellow")
    assert spawn.usd_path != assets.registry.cup_usd_path("yellow")
    assert "wrappers" in spawn.usd_path.replace("\\", "/")


def test_the_wrapper_adds_the_schema_without_copying_the_geometry():
    """It must *reference* the cached layer: a wrapper that duplicated the mesh would fork the asset silently.

    Checked as text, which is what the wrapper is — three committed lines of USD. `tools/diag_cup.py` opens it as a
    stage and composes the reference through it, which is the stronger check and needs ``pxr``.
    """
    from pathlib import Path

    import assets.registry

    _require_cached_cups()
    for colour in ("yellow", "green", "blue"):
        wrapper = Path(assets.registry.cup_rigid_usd_path(colour))
        assert wrapper.is_file(), f"{wrapper} is not committed"
        text = wrapper.read_text(encoding="utf-8")
        assert "PhysicsRigidBodyAPI" in text, f"{colour}'s wrapper does not apply the rigid-body schema"
        assert f"cup_{colour}.usd" in text, f"{colour}'s wrapper does not reference its own cached layer"
        assert "references = @" in text, f"{colour}'s wrapper does not reference anything"


def test_the_reference_cup_constants_describe_a_hollow_cup_that_widens_upward():
    """The measured shape, pinned as a *shape* so a future tidy-up cannot quietly make it a cylinder again.

    Both properties are load-bearing rather than cosmetic. Widening upward is what makes the contact normal point up
    and inward, so closing jaws drive the object toward their centre line instead of along the one axis flat pads
    cannot block. Being hollow is what makes the cup 0.43 N rather than the proxy's 2.50 N.
    """
    from tasks.move_cup.assets import (
        REFERENCE_CUP_BASE_RADIUS,
        REFERENCE_CUP_MATERIAL_VOLUME,
        REFERENCE_CUP_TAPER_END_RADIUS,
    )

    assert REFERENCE_CUP_RIM_RADIUS > REFERENCE_CUP_TAPER_END_RADIUS > REFERENCE_CUP_BASE_RADIUS, (
        "the reference cup's outer wall has to widen upward for a closing jaw to centre it"
    )
    envelope = math.pi / 3.0 * REFERENCE_CUP_HEIGHT * (
        REFERENCE_CUP_RIM_RADIUS**2 + REFERENCE_CUP_RIM_RADIUS * REFERENCE_CUP_BASE_RADIUS
        + REFERENCE_CUP_BASE_RADIUS**2
    )
    assert REFERENCE_CUP_MATERIAL_VOLUME < 0.5 * envelope, (
        "the reference cup is a shell; a material volume near its envelope would be a solid cone"
    )
    mass = REFERENCE_CUP_MATERIAL_VOLUME * CUP_DENSITY
    assert mass == pytest.approx(0.0437, abs=1.0e-4), "the reference cup weighs 0.43 N, not the proxy's 2.50 N"
    proxy_mass = math.pi * CUP_RADIUS**2 * CUP_HEIGHT * CUP_DENSITY
    assert proxy_mass / mass == pytest.approx(5.8, abs=0.1)
