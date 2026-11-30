"""Explicit USD mass reaches the Newton importer (docs/02-tasks §14.8)."""

import pytest


@pytest.mark.parametrize("field,value", [("mass", 0.055), ("density", 900.0)])
def test_schema_free_rigid_body_honors_explicit_mass(field, value):
    from pxr import Usd, UsdGeom, UsdPhysics
    from deps import MassPropertiesCfg, resolve_symbol
    from isaaclab.sim import schemas
    from deps.spawn_mass import explicit_spawn_mass

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    cube = UsdGeom.Cube.Define(stage, "/Asset/Body")
    cube.CreateSizeAttr(0.1)
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.SetDefaultPrim(root)
    original = schemas.modify_mass_properties
    with explicit_spawn_mass():
        schemas.modify_mass_properties(
            "/Asset", MassPropertiesCfg(**{field: value}), stage
        )
    assert schemas.modify_mass_properties is original
    assert cube.GetPrim().HasAPI(UsdPhysics.MassAPI)
    attr = UsdPhysics.MassAPI(cube.GetPrim())
    assert getattr(attr, "Get" + field.title() + "Attr")().Get() == pytest.approx(value)
    builder = resolve_symbol("ModelBuilder")[0]()
    builder.add_usd(stage)
    expected = value if field == "mass" else value * 0.1**3
    assert builder.body_mass == pytest.approx([expected], rel=1e-5)


def test_existing_schema_and_failed_scope_are_preserved():
    from pxr import Usd, UsdGeom, UsdPhysics
    from isaaclab.sim import schemas
    from deps.spawn_mass import ensure_mass_schema, explicit_spawn_mass

    stage = Usd.Stage.CreateInMemory()
    prim = UsdGeom.Xform.Define(stage, "/Body").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(0.23)
    ensure_mass_schema(prim)
    assert mass.GetMassAttr().Get() == pytest.approx(0.23)
    original = schemas.modify_mass_properties
    with pytest.raises(RuntimeError, match="construction failed"):
        with explicit_spawn_mass():
            raise RuntimeError("construction failed")
    assert schemas.modify_mass_properties is original
