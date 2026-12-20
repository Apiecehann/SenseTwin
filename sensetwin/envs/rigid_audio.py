"""Check declared receivers and rigid evidence before binding live labels."""

from pathlib import Path


def capability_gaps(cfg):
    """Report missing inputs without constructing a simulation."""
    from .audio_motion.rigid_cuboids import declarations

    if declarations(cfg) and not cfg.sensors.audio_entries():
        return tuple(_members(cfg))
    return tuple(_receivers(cfg.sensors)) + tuple(_members(cfg))


def _receivers(sensors):
    entries = sensors.audio_entries()
    if not entries:
        yield "declare observed PBR microphones with poses"
        return
    if not all(_observed(entry) for entry in entries):
        yield "each PBR microphone needs an observed pose"


def _observed(entry):
    return all((entry.role == "observe", entry.renderer == "pbr",
                entry.pos is not None, bool(entry.bind)))


def _members(cfg):
    if "deformable" in cfg.meta.tags:
        yield "deformation needs measured local traction and slip history"
        return
    if getattr(cfg.scene, "tap_fixture", None) is not None:
        yield "supply acoustic models for the striker and fixture rails"
        return
    yield from _rigid_inputs(cfg)


def _rigid_inputs(cfg):
    table = getattr(cfg.scene, "table", None)
    if not getattr(getattr(table, "spawn", None), "size", None):
        yield "supply table collider dimensions"
    yield from _geometry(cfg)


def _geometry(cfg):
    from .audio_motion.rigid_cuboids import declarations

    if declarations(cfg):
        return
    scene = cfg.scene
    if hasattr(scene, "plate") and hasattr(scene, "cube"):
        yield "supply matching cube and plate models with edge conditions"
        return
    yield from _shapes(scene)


def _shapes(scene):
    spawn = getattr(getattr(scene, "specimen", None), "spawn", None)
    if getattr(spawn, "radius", None):
        yield "need curved traction model and acoustic materials"
        return
    if getattr(spawn, "size", None):
        yield "declare cuboid acoustic materials and bind all colliders"
        return
    yield from _missing_blocks(scene)


def _missing_blocks(scene):
    from sensetwin.content.audio_geometry.collide import BLOCKS

    for member in BLOCKS:
        if not _asset(scene, member):
            yield f"supply a rigid {member} USD with acoustic geometry"


def _asset(scene, member):
    entity = getattr(scene, member, None)
    return getattr(getattr(entity, "spawn", None), "usd_path", None)


def eligible(cfg, *, required=False):
    """Missing declarations can disable auto. Broken assets always fail."""
    if required and not cfg.sensors.audio_entries():
        _place_receivers(cfg)
    return _validate(cfg, required)


def _place_receivers(cfg):
    from .audio_motion.rigid_cuboids import install_rig

    table = getattr(cfg.scene, "table", None)
    if getattr(getattr(table, "spawn", None), "size", None):
        install_rig(cfg)


def _validate(cfg, required):
    gaps = capability_gaps(cfg)
    if gaps:
        if required:
            raise ValueError("measured PBR requires: " + "; ".join(gaps))
        return False
    _check_scene(cfg)
    return True


def _check_scene(cfg):
    from sensetwin.content.audio_geometry.collide import BLOCKS

    from .audio_motion.rigid_cuboids import blocks, install_rig

    _require_bindings(cfg)
    if blocks(cfg):
        if not cfg.sensors.audio_entries():
            install_rig(cfg)
        return
    _verify_pair(cfg, BLOCKS)


def _verify_pair(cfg, pair):
    for member in pair:
        _verify_block(Path(_asset(cfg.scene, member)), member)


def _require_bindings(cfg):
    if cfg.scene.num_envs != 1:
        raise ValueError("measured PBR requires one world")
    if cfg.robot != "franka_panda":
        raise ValueError("hand collider binding requires --robot franka_panda")


def _surface(root, path, member):
    from pxr import UsdPhysics

    surface = root.GetChild("surface")
    if not surface or not surface.HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError(f"missing {member} collision surface: {path}")
    return surface


def _verify_block(path, member):
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    from sensetwin.content.audio_geometry.collide import block_geometry

    if not path.is_file():
        raise FileNotFoundError(f"missing {member} acoustic asset: {path}")
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    surface = _surface(root, path, member)
    mesh = UsdGeom.Mesh(surface)
    (points, faces), (mass, _, _) = block_geometry(member)
    matches = (
        np.array_equal(mesh.GetPointsAttr().Get(), points.astype("f")),
        np.array_equal(mesh.GetFaceVertexIndicesAttr().Get(), faces.ravel()),
        UsdPhysics.MassAPI(root).GetMassAttr().Get() == np.float32(mass),
        UsdGeom.GetStageMetersPerUnit(stage) == 1.0,
        not UsdGeom.Xformable(surface).GetOrderedXformOps(),
    )
    if not all(matches):
        raise ValueError(f"{member} needs matching acoustic geometry: {path}")


def rigid_observer(env):
    from .audio_motion.acceptance_audio import AcceptanceAudioObserver

    _validate(env.cfg, required=True)
    contacts = env.cfg.sensors.automatic_contacts
    if not getattr(contacts, "capture_substeps", False):
        raise ValueError("measured PBR requires substep point capture")
    return AcceptanceAudioObserver(env)
