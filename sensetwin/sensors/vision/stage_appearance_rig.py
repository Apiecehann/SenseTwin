"""What a scene built, read back off the stage: the rig's prims, the surfaces, and the live state a draw writes into.

:class:`StageRigLight`, :class:`StageRig` and :class:`StageAppearance` are what a resolution answers with,
:func:`stage_rig` reads a config's lights back off the prims a scene built, and :func:`stage_appearance` is the one
resolution an environment makes when it is built. It is separate because a draw must write into the stage the scene was
built on. Every name is re-exported by ``hardware/sensors/stage_appearance.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sensetwin.sensors.vision.appearance import ShapeRow
from sensetwin.sensors.vision.stage_appearance_lights import stage_light_path
from sensetwin.sensors.vision.stage_appearance_names import STAGE_DOME_PATH
from sensetwin.sensors.vision.stage_appearance_surfaces import stage_map_rows, stage_surfaces


@dataclass(frozen=True, slots=True)
class StageRigLight:
    """One light of a rig, as the stage holds it.

    Attributes:
        name: The rig key.
        kind: One of :data:`sensetwin.sensors.appearance.LIGHT_KINDS`.
        prims: The light's prims — **one** for a directional light, one per environment for a spot.
        paths: Those prims' paths, in the same order, for a report or a failure message.
    """

    name: str
    kind: str
    prims: tuple[Any, ...]
    paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StageRig:
    """A rig as it stands on a stage: one entry per light, and the scene's own light.

    Attributes:
        stage: The USD stage the prims stand on — carried rather than resolved again where a draw happens, because a
            draw must write into the stage the scene was built on and not into whatever is current.
        lights: The rig's lights, in the config's order.
        dome: The scene's own light prim — the one a rig **replaces**, as the tracer's rig replaces the renderer's own
            light — or ``None`` for a scene that declares none.
    """

    stage: Any
    lights: tuple[StageRigLight, ...]
    dome: Any | None

    def light(self, name: str) -> StageRigLight | None:
        """Returns the light a rig key names, or ``None``."""
        for entry in self.lights:
            if entry.name == name:
                return entry
        return None


def stage_rig(stage: Any, namespace: str, lighting: Any, *, dome_path: str = STAGE_DOME_PATH) -> StageRig:
    """Resolves a rig's config to the prims a scene built for it.

    Read back off the stage rather than remembered from the config, for the reason this tier's read-backs exist: what a
    run *stated* and what the scene *built* are two statements, and a light no prim was built for would otherwise be a
    draw that changes nothing.

    Args:
        stage: The USD stage the scene was built on.
        namespace: The scene's environment namespace *as a pattern*, e.g. ``/World/envs/env_.*`` — what
            ``{ENV_REGEX_NS}`` expands to, and what resolves a spot's one prim per environment in environment order.
        lighting: The rig's config.
        dome_path: Where the scene's own light stands.

    Returns:
        The rig, with an empty ``prims`` for a light no prim was built for.
    """
    from isaaclab.sim.utils import find_matching_prims

    lights: list[StageRigLight] = []
    for name, light in lighting.lights.items():
        pattern = stage_light_path(name, light.kind, env_prim_path=namespace)
        prims = tuple(find_matching_prims(pattern, stage))
        lights.append(
            StageRigLight(
                name=str(name),
                kind=str(light.kind),
                prims=prims,
                paths=tuple(str(prim.GetPath()) for prim in prims),
            )
        )
    dome = stage.GetPrimAtPath(dome_path)
    return StageRig(stage=stage, lights=tuple(lights), dome=dome if dome.IsValid() else None)


@dataclass(frozen=True, slots=True)
class StageAppearance:
    """The live stage state an appearance is written into: the stage, its rig, and the surfaces a draw can name.

    The counterpart of :class:`sensetwin.sensors.appearance.TracerAppearance`, and the reason the tier's draws are
    backend-neutral: one of the two is resolved when an environment is built, and :func:`tasks.env.ManipulationTaskEnv`
    hands the same :class:`~sensetwin.sensors.appearance.PaintState` and
    :class:`~sensetwin.sensors.appearance.MapState` values to whichever it has.

    Attributes:
        stage: The USD stage the scene was built on.
        rig: The rig's prims, one per light — and the scene's own light, which a rig replaces.
        rows: Every paintable surface, in the shape a paint target is resolved against
            (:class:`~sensetwin.sensors.appearance.ShapeRow`).
        mappable: The subset that carries a UV set, in the shape a texture target is resolved against.
        paths: Row index to prim path, which is what a writer needs and a row does not carry.
    """

    stage: Any
    rig: StageRig
    rows: tuple[ShapeRow, ...]
    mappable: tuple[ShapeRow, ...]
    paths: Mapping[int, str]


def stage_appearance(env: Any, lighting: Any) -> StageAppearance | None:
    """Returns the live stage behind an environment's cameras, or ``None`` when it has no scene.

    Resolved once, when the environment is built, for the reason the tracer's own resolution is: the surfaces a paint
    can name exist then and not before, and a draw that resolves them per episode would match a scene that has moved.

    Args:
        env: The environment, i.e. a :class:`tasks.env.ManipulationTaskEnv`.
        lighting: The rig's config, which names the lights the scene was asked for.

    Returns:
        The live stage state, or ``None`` for an environment with no scene.
    """
    from isaaclab.sim.utils import get_current_stage

    scene = getattr(env, "scene", None)
    if scene is None:
        return None
    stage = get_current_stage()
    rows = stage_surfaces(stage)
    return StageAppearance(
        stage=stage,
        rig=stage_rig(stage, str(scene.env_regex_ns), lighting),
        rows=rows,
        mappable=stage_map_rows(stage, rows),
        paths={row.index: row.label for row in rows},
    )
