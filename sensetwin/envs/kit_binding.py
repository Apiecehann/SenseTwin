"""What writes a scene config from what a run declares: its appearance, its sensors, and its frames.

A scene field is an entity, so what a scene *is* has to be decided while the config is being built: these are the
writers — :func:`bind_appearance` writes a rig's lights, :func:`bind_sensors` one entity per declared sensor — and the
entity and frame readers a sensor's bind is resolved against. Separate from :mod:`tasks.kit` so the scene class and
what fills it in can be read apart.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from sensetwin.sim.backends import SensorBaseCfg
from sensetwin.sensors.vision.camera import BIND_WORLD, CAMERA_ENTITY_PREFIX, bind_segments
from sensetwin.sensors.vision.renderers import APPEARANCE_STAGE, RENDERERS, RENDERER_NEWTON_WARP, RendererSpec
from sensetwin.sensors.vision.stage_appearance import STAGE_RIG_FIELD_PREFIX, rig_fields

if TYPE_CHECKING:  # the scene class is the face module's, which imports this one for its binders
    from sensetwin.envs.kit import TaskSceneCfg


def bind_appearance(
    scene: TaskSceneCfg,
    appearance: Any,
    *,
    renderers: Sequence[RendererSpec] = (RENDERERS[RENDERER_NEWTON_WARP],),
) -> TaskSceneCfg:
    """Writes a rig's lights into the scene as **entities**, and clears the ones a rig no longer declares.

    Called from the task config's own ``__post_init__``, next to :func:`bind_sensors` and for the same reason: a scene
    field is an entity, so what a scene *is* has to be decided while the config is being built. For the tracer this
    does nothing at all — a rig is an array written per reset, and the scene already carries the one ``DomeLight`` every
    frame ignores (``docs/envs/appearance.md``). For a backend that reads the stage it is the whole reason the rig can be
    drawn at all: a light's prim has to exist before the camera sensor creates its render product, and a scene entity is
    built before the simulation starts, where an entity authored at a reset is measured not to reach the frame
    (:mod:`sensetwin.sensors.stage_appearance`).

    **The set of backends, because a run may carry more than one.** What decides is whether *any* camera of this run
    renders with a backend whose spec draws the appearance into the **stage** — asked of the specs, so a further
    backend needs no change here — and a run whose cameras name different backends therefore writes the prims as soon as
    one of them reads them (``docs/envs/appearance.md``).

    Args:
        scene: The scene config to write into.
        appearance: The task's :class:`tasks.appearance.AppearanceCfg`.
        renderers: The backends this run's cameras render with [-] — every distinct one, from
            :meth:`tasks.cfg.SensorsCfg.renderer_backends`. Empty for a run that carries no camera, because a rig is
            drawn *by* a camera: a light prim no frame reads is a prim this task did not ask for.

    Returns:
        The same scene config.

    Raises:
        ValueError: If a rig key has no character a USD prim name can hold, which would name a prim nothing could find.
    """
    lighting = getattr(appearance, "lighting", None)
    wanted: dict[str, Any] = {}
    reads_the_stage = any(spec.draws_appearance == APPEARANCE_STAGE for spec in renderers)
    if lighting is not None and bool(getattr(lighting, "enabled", False)) and reads_the_stage:
        wanted = dict(rig_fields(lighting))
    # Both directions, as `bind_sensors` does it: a rig light the scene no longer declares must be **None** rather than a
    # prim nothing draws, because a scene field left in place is a light prim in every frame.
    for name in [key for key in vars(scene) if key.startswith(STAGE_RIG_FIELD_PREFIX)]:
        setattr(scene, name, wanted.pop(name, None))
    for name, cfg in wanted.items():
        setattr(scene, name, cfg)
    return scene


def bind_sensors(
    scene: TaskSceneCfg,
    sensors: Any,
    *,
    update_period: float,
) -> TaskSceneCfg:
    """Writes one scene entity per declared sensor, and clears the ones this run does not declare.

    The scene carries one *field* per sensor, and a scene field is an entity: a sensor with no field cannot be spawned,
    and a sensor the run did not declare must be ``None`` rather than one nothing asked for. So both directions are
    written here — the field each entry's kind names for it, and ``None`` for every sensor field the scene holds that
    this block does not declare. **A sensor the scene class does not declare needs no declaration**: Isaac Lab builds one
    entity per attribute of the scene config, so a name is carried by writing it, which is what makes the set of sensors
    the sheet's rather than the class's.

    **What an entry becomes is its kind's answer** (:meth:`sensetwin.sensors.kinds.SensorKind.build`), so nothing here
    knows a sensor: a camera entry becomes a camera config under ``camera_<name>``, a contact entry a contact sensor
    config under its own name, and a further kind is a registry row rather than a branch in this function. The run-wide
    statements a kind may read — the backend a camera whose entry names none renders with, the lens stated for all of
    them, the cadence — are handed to the builder as one context, and a kind that has no use for one ignores it.

    Args:
        scene: The scene config to write into.
        sensors: The task config's :class:`tasks.cfg.SensorsCfg`: one entry per sensor, in the order the run carries
            them. The order is what a recording's panel order and an observation group's axis order are.
        update_period: Seconds between refreshes [s] for a kind that does not state its own. Every kind this tier carries
            answers for itself — a camera at :data:`sensetwin.sensors.camera.CAMERA_UPDATE_PERIOD`, a pad at
            :data:`sensetwin.sensors.tactile.PAD_UPDATE_PERIOD`, a contact sensor every simulation step — so this is the
            run's statement of what it reads at, which a further kind is handed and may take.

    Returns:
        The same scene config.

    Raises:
        ValueError: If two entries would write the same scene field, if a sensor's name would take a scene entity that
            is not a sensor, if a camera entry's bind names a frame this scene does not carry, or if an entry is refused
            by its own kind's builder.
    """
    wanted: dict[str, Any] = {}
    for entry in sensors.entries:
        kind = entry.kind_row()
        field = kind.field(entry.name)
        if field in wanted:
            raise ValueError(
                f"two sensors of this run would be the scene's {field!r} (the second is {entry.name!r}); a sensor's "
                f"name is the entity it becomes, so two sensors cannot share one"
            )
        held = vars(scene).get(field, None)
        if field in vars(scene) and held is not None and not isinstance(held, SensorBaseCfg):
            raise ValueError(
                f"a {kind.name} sensor named {entry.name!r} would take the scene's own {field!r} entity "
                f"({type(held).__name__}); a sensor's name is the entity it becomes, so it cannot be the name of "
                f"something the scene already carries"
            )
        bind = str(getattr(entry, "bind", "") or "").strip()
        if kind.bind_frame() and bind and bind != BIND_WORLD:
            # Resolved rather than only checked: the same call is what says a bind names a frame of *this* scene. A
            # camera in the world states `world`, which is not an entity and has nothing to resolve. Asked of the
            # **kind**, because two kinds share the field and mean different things by it: a camera's bind is a scene
            # entity, a tactile sensor's is a body name only the built model carries
            # (`sensetwin.sensors.kinds.SensorKind.bind_frame`).
            bind_entity(scene, bind)
        wanted[field] = kind.build(
            entry,
            renderer=sensors.renderer,
            projection=sensors.projection,
            fov_deg=sensors.fov_deg,
            update_period=update_period,
        )
    # Every sensor field the scene holds, whoever wrote it: a sensor this run does not declare is one that is never
    # constructed rather than one that draws and is ignored. Membership is the *value* and not a name prefix, because a
    # kind's entity may be named anything — a contact sensor's is its own name.
    held = {name for name, value in vars(scene).items() if isinstance(value, SensorBaseCfg)}
    for field in held | set(wanted):
        setattr(scene, field, wanted.get(field))
    return scene


ENV_NAMESPACE: str = "{ENV_REGEX_NS}"
"""The placeholder a config states a prim path with, which the scene builder replaces with the environment's own [-].

Named here because :func:`scene_entity_names` has to read a prim path in *both* spellings: a config is written with the
placeholder and a built scene has had it rewritten in place, so the same entity has two paths depending on when a
caller looks at it.
"""


def scene_entity_names(scene: Any, *, namespace: str | None = None) -> dict[str, str]:
    """Returns the scene's own entities, keyed by the relative prim path a bind names them with [-].

    The one mapping between the two names a frame has: the **entity** a scene config carries (``robot``, ``table``) and
    the **prim path** a bind is written with (``Robot``, ``Table``). Read off the scene config, which is where a prim path
    is stated and which is the only thing that knows the answer *before* a stage exists — so a misspelt bind is a config
    error rather than a camera the sim spawns under a prim nobody meant.

    **Two spellings of the same path, because building a scene rewrites it.** A config states ``{ENV_REGEX_NS}/Robot``
    and the scene builder replaces the placeholder *in place* with the environment namespace it was given, so a config
    read after its environment was built carries ``/World/envs/env_.*/Robot``. ``namespace`` is that expanded prefix, for
    a caller that has the built scene; without it only the placeholder spelling is understood.

    The cameras are excluded, and so is every other sensor: a camera bolted to another camera is a statement about a
    frame that is itself a statement, a sensor's ``prim_path`` is often a body *expression* rather than one prim
    (``{ENV_REGEX_NS}/Robot/panda_.*finger``), and a bind is a path to a prim. So is anything spawned outside an
    environment — the dome light at ``/World/Light`` is one prim for the whole stage rather than one per environment, and
    a bind is a path *within* one environment.

    Args:
        scene: The scene config, before or after :func:`bind_sensors` has written sensors into it.
        namespace: The expanded environment prefix, e.g. ``/World/envs/env_.*``, or ``None`` for the placeholder
            spelling only.

    Returns:
        Entity name by relative prim path, in the scene's own field order.
    """
    cameras = {
        name for name in vars(scene) if name.startswith(CAMERA_ENTITY_PREFIX)
    }
    by_path: dict[str, str] = {}
    for name, entity in vars(scene).items():
        if name in cameras or isinstance(entity, SensorBaseCfg):
            continue
        prim_path = getattr(entity, "prim_path", None)
        if not isinstance(prim_path, str):
            continue
        relative = _relative_prim_path(prim_path, namespace)
        if relative:
            by_path.setdefault(relative, name)
    return by_path


def _relative_prim_path(prim_path: str, namespace: str | None) -> str | None:
    """Returns the part of a prim path below the environment, or ``None`` when it is not under one."""
    for prefix in (ENV_NAMESPACE, namespace):
        if prefix and prim_path.startswith(f"{prefix}/"):
            return prim_path[len(prefix) + 1 :]
    return None


def scene_frames(scene: Any, *, namespace: str | None = None) -> tuple[str, ...]:
    """Returns the frames a camera may be bound to, as prim paths relative to the environment [-].

    See :func:`scene_entity_names`, which is where the answer comes from; this is its keys, for a message or a check
    that wants to name what a scene carries.
    """
    return tuple(scene_entity_names(scene, namespace=namespace))


def bind_entity(scene: Any, bind: str | None, *, namespace: str | None = None) -> tuple[str, str | None]:
    """Returns the scene entity a bind names and the body under it, refusing a bind the scene does not carry.

    A bind is a path within one environment (:func:`sensetwin.sensors.camera.bind_segments`), so its head is a scene
    entity and the rest is a path under it: ``"Robot/panda_hand"`` is the ``robot`` entity and the ``panda_hand`` body
    of it, and ``"Table"`` is the table itself. What a *body* name means is the asset's own — a link of an articulation,
    which the USD importer names — and only the thing that holds the asset can say whether it exists.

    Args:
        scene: The scene config.
        bind: The bind, which must name a frame and not the world.
        namespace: The expanded environment prefix, for a config whose prim paths the scene builder has rewritten.

    Returns:
        The entity's name and the body under it, or ``None`` for the entity itself.

    Raises:
        ValueError: If the bind names no frame at all (the world, which is not an entity), or names an entity this scene
            does not carry.
    """
    entity, rest = bind_segments(bind)
    by_path = scene_entity_names(scene, namespace=namespace)
    if entity is None or entity not in by_path:
        raise ValueError(
            f"a camera bolted to {bind!r} is bolted to a frame this scene does not carry; its frames are "
            f"{list(by_path)}. `world` is the one frame that is not an entity"
        )
    return by_path[entity], (rest[0] if rest else None)


def frame_position(env: Any, scene: Any, bind: str | None) -> Any:
    """Returns the live world position of the frame a bind names [m], one ``(3,)`` row per environment.

    What a levelled mount is written from (:func:`sensetwin.sensors.camera.install_level`): the camera rides this frame's
    *position*, so the camera tier needs it at every read and the scene is what can read it. **The physics, not the
    stage**: a body's world pose is what the simulator holds, and it is the same number the renderer will place the
    camera from.

    Args:
        env: The built environment.
        scene: The scene config the environment was built from, for the entity names.
        bind: The bind of a levelled mount; it must name a frame of this scene.

    Returns:
        A ``(num_envs, 3)`` array of world positions [m], on the host — a copy, so a caller can hold it while the next
        step writes new ones.

    Raises:
        ValueError: If the bind names no frame of this scene, or the entity has no such body.
    """
    namespace = getattr(env.scene, "env_regex_ns", None)
    entity, body = bind_entity(scene, bind, namespace=namespace)
    asset = env.scene[entity]
    if body is None:
        return asset.data.root_link_pose_w.torch[:, :3].detach().to("cpu").numpy().astype(float)
    rows, names = asset.find_bodies([body.rsplit("/", 1)[-1]], preserve_order=True)
    if not len(rows):
        raise ValueError(
            f"a camera is bolted to {bind!r} and {entity!r} has no body {body!r}; it has {', '.join(names)}"
        )
    poses = asset.data.body_link_pose_w.torch
    return poses[:, int(rows[0]), :3].detach().to("cpu").numpy().astype(float)
