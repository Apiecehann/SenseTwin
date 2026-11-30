"""Honor explicit spawn mass on schema-free source bodies (docs/02-tasks §14.8)."""

from contextlib import contextmanager


def ensure_mass_schema(prim):
    """Stop at the same mass-bearing boundary as upstream's nested writer."""
    from pxr import UsdPhysics

    if prim.HasAPI(UsdPhysics.MassAPI):
        return
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.MassAPI.Apply(prim)
        return
    for child in prim.GetChildren():
        ensure_mass_schema(child)


@contextmanager
def explicit_spawn_mass():
    """Supply missing schemas during construction and always restore the writer."""
    from isaaclab.sim import schemas
    from isaaclab.sim.utils import get_current_stage

    original = schemas.modify_mass_properties

    def modify(prim_path, cfg, stage=None):
        stage = get_current_stage() if stage is None else stage
        prim = stage.GetPrimAtPath(prim_path)
        if prim.IsValid():
            ensure_mass_schema(prim)
        return original(prim_path, cfg, stage)

    schemas.modify_mass_properties = modify
    try:
        yield
    finally:
        schemas.modify_mass_properties = original
