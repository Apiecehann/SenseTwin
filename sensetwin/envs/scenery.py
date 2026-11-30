"""Optional stage scenery, selected by name (docs/02-tasks §14)."""

from sensetwin.assets.cache import cache_root
from sensetwin.assets.registry import require


def _factory(env):
    from sensetwin.sim.deps.stage_decor import factory_workbench

    require("embodied_room", what="factory scenery")
    require("workbench_materials", what="factory scenery")
    room = (
        cache_root()
        / "embodied_room/robobench/assets/rooms/factory001/scene_visual.usd"
    )
    factory_workbench(
        env,
        room,
        seed=int(env.cfg.seed),
        texture_dir=cache_root() / "models" / "scenery",
    )


def _audio_factory(env):
    from sensetwin.sim.deps.stage_audio import refine_workpiece
    _factory(env)
    refine_workpiece(env)


def _laboratory(env):
    from sensetwin.sim.deps.lab_scenery import laboratory_workbench
    laboratory_workbench(env)


def _indoor_office(env):
    from sensetwin.sim.deps.indoor_scenery import indoor_office
    indoor_office(env)


def _lab_real2sim(env):
    from sensetwin.sim.deps.lab_real2sim_scenery import lab_real2sim_workbench
    lab_real2sim_workbench(env)


SCENERIES = {
    "indoor-office": _indoor_office,
    "factory": _factory,
    "factory-audio": _audio_factory,
    "laboratory": _laboratory,
    "lab-real2sim": _lab_real2sim,
}


def bind_scenery(cfg):
    if getattr(cfg, "scenery", "") != "tabletop":
        return
    from sensetwin.sim.deps import AssetBaseCfg, UsdFileCfg
    from sensetwin.sim.deps.tabletop import tabletop_stage
    cfg.scene.tabletop_collection = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TabletopCollection",
        spawn=UsdFileCfg(usd_path=str(tabletop_stage(int(cfg.seed)))),
    )


def install_scenery(env):
    name = getattr(env.cfg, "scenery", "")
    if not name or name == "tabletop":
        return
    try:
        build = SCENERIES[name]
    except KeyError:
        raise ValueError(
            f"unknown scenery {name!r}; available: {', '.join(SCENERIES)}"
        ) from None
    from sensetwin.sensors.vision.renderers import APPEARANCE_STAGE

    unsupported = [
        view
        for view in env.cfg.sensors.views
        if env.cfg.sensors.backend_of(view).draws_appearance != APPEARANCE_STAGE
    ]
    if unsupported:
        raise ValueError(
            f"scenery {name!r} requires a USD-stage renderer; unsupported views: {unsupported}"
        )
    build(env)
    env._scenery_installed = True
    refresh_scenery(env)


def refresh_scenery(env):
    from sensetwin.sensors.vision.camera import camera_entity_name

    context = env.scene.sim.render_context
    for view in env.cfg.sensors.views:
        sensor = env.scene[camera_entity_name(view)]
        renderer = context.get_renderer(sensor.cfg.renderer_cfg)
        invalidate = getattr(renderer, "invalidate_stage", None)
        if invalidate is not None:
            invalidate()
    context.reset_transform_cadence()


def draw_scenery(env, generator, worlds):
    """Explicit replay draws vary the room's per-run material seed."""
    if not getattr(env, "_scenery_installed", False):
        return
    import torch
    from sensetwin.sim.deps.stage_decor import vary_factory

    seed = int(torch.randint(0, 2**31 - 1, (), generator=generator))
    vary_factory(
        env, seed=seed, worlds=worlds, texture_dir=cache_root() / "models" / "scenery"
    )
    refresh_scenery(env)
