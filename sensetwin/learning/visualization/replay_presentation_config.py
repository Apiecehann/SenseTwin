"""Presentation-only camera and lighting choices (docs/11-recording §14)."""
from dataclasses import dataclass, field, replace

from sensetwin.sim.deps.settings import build, read_settings
from sensetwin.sensors.kinds import SensorCfg
from sensetwin.envs.appearance import LightingCfg


@dataclass
class PresentationCfg:
    cameras: tuple[SensorCfg, ...] = ()
    lighting: LightingCfg = field(default_factory=LightingCfg)
    shadows: bool = False

    def __post_init__(self):
        names = [camera.name for camera in self.cameras]
        if len(names) != len(set(names)):
            raise ValueError("presentation camera names must be unique")
        if any(camera.kind != "camera" or camera.role != "record" for camera in self.cameras):
            raise ValueError("presentation cameras must have kind=camera and role=record")


def read_presentation_config(path):
    source, settings = read_settings(path)
    return build(PresentationCfg, settings, source)


def add_presentation_cameras(cfg, presentation):
    """Add views after source identity validation; never replace an original view."""
    names = {entry.name for entry in cfg.sensors.entries}
    collisions = names.intersection(camera.name for camera in presentation.cameras)
    if collisions:
        raise ValueError(f"presentation cameras collide with source sensors: {sorted(collisions)}")
    cfg.sensors.entries = (*cfg.sensors.entries, *presentation.cameras)
    if presentation.lighting.enabled:
        cfg.appearance.lighting = presentation.lighting


def apply_presentation_shadows(env, views, enabled):
    """Set the pinned tracer's live render options; no physics properties change."""
    if not enabled:
        return
    import warp as wp
    from sensetwin.sensors.vision.appearance import tracer_appearance
    for view in views:
        if env.cfg.sensors.backend_of(view).name != "newton_warp":
            raise ValueError("presentation shadows currently require newton_warp")
        appearance = tracer_appearance(env, views=(view,))
        if appearance is None:
            raise ValueError(f"presentation view {view!r} has no tracer")
        appearance.config.enable_shadows = True
        context = appearance.context
        context.lights_cast_shadow = wp.array(
            [True] * len(context.lights_active), dtype=wp.bool, device=appearance.device)
