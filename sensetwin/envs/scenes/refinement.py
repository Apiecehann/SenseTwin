"""Task-owned refinement of audio-oriented workpiece scenes."""

from sensetwin.content.stage_audio import decorate_stage, require_maps
from sensetwin.content.stage_tap import _area
from sensetwin.envs.scenes.lighting import light_workpiece


def refine_workpiece(env) -> None:
    """Decorate one task scene and apply its task-owned lighting."""
    from isaaclab.sim.utils import get_current_stage

    require_maps()
    interaction = _interaction(env)
    stage = get_current_stage()
    for world in range(env.num_envs):
        decorate_stage(stage, f"/World/envs/env_{world}", interaction)
        _author_contents_light(env, stage, world)
    light_workpiece(env)


def _interaction(env) -> str:
    interaction = getattr(env.cfg, "interaction", "")
    if interaction:
        return interaction
    return {
        "OSL-DrawerCycle-Warp-v0": "drawer",
        "OSL-AudioHinge-Warp-v0": "hinge",
        "OSL-SpringButton-Warp-v0": "button",
        "OSL-ThreadCycle-Warp-v0": "screw",
        "OSL-SliceFruit-Warp-v0": "cut",
    }[env.cfg.meta.task_id]


def _author_contents_light(env, stage, world: int) -> None:
    if not any(
        view.kind == "camera"
        and view.name == "contents"
        and view.bind == "AudioSpecimen"
        for view in env.cfg.sensors.entries
    ):
        return
    path = f"/World/envs/env_{world}/AudioSpecimen/ContentsInspection"
    _area(stage, path, (0, 0, 0.038), (0, 0, -0.03), (0.025, 0.025), 1200.0, (1.0, 1.0, 1.0))
