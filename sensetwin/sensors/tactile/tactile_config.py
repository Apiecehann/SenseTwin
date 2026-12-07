"""What one tactile entry resolves to, and the configuration of the sensor that reads it.

:func:`tactile_renderer` and :func:`tactile_entity_name` are the two names an entry becomes, :func:`pad_grid` and
:func:`pad_spec` the grid, the asset and the placement behind them, and :class:`TactileSensorCfg` is what a scene
builds one entity from — with :class:`TactileSensorData`, the buffer a read fills. It is separate from
:mod:`sensetwin.sensors.tactile` because a config is what a *file* states rather than what a sensor does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sensetwin.sim.backends import SensorBaseCfg, configclass
from sensetwin.sensors.tactile.gel import PAD_ATTACHMENTS, GelMaterial, PadSpec
from sensetwin.sensors.kinds import SensorCfg
from sensetwin.sensors.tactile.pad import PadGrid
from sensetwin.sensors.tactile.tactile_constants import PAD_CAST_COAT, PAD_CASTS, TACTILE_ENTITY_PREFIX, TACTILE_RENDERER_VBTS, TACTILE_RENDERERS


def tactile_renderer(name: str) -> str:
    """Returns the renderer a pad entry names, or the tier's only one when it names none.

    Unlike a camera's backend there is no *run-wide* statement to fall back on — the block's ``renderer`` is the camera
    half's default — so "nothing stated" resolves here, in the one place the tier's table is read.

    Args:
        name: The entry's ``renderer`` [-], or ``""``.

    Returns:
        The renderer's name, which is one of :data:`TACTILE_RENDERERS`.

    Raises:
        ValueError: If no renderer this tier carries has that name. The message names the ones there are, so a misspelt
            renderer is a message rather than a depth plane nobody fitted.
    """
    wanted = str(name or "").strip() or TACTILE_RENDERER_VBTS
    if wanted not in TACTILE_RENDERERS:
        raise ValueError(
            f"is not a renderer a pad can be drawn by ({wanted!r}); a pad's renderers are "
            f"{list(TACTILE_RENDERERS)}. The tier's three camera backends are not among them: a pad is drawn by a ray "
            f"cast this tier owns and not by a backend handed the model's shape BVH — what those rays are *cast at* is "
            f"`cast_at` (`docs/sensors_and_calibration.md`)"
        )
    return wanted


def tactile_cast(name: str) -> str:
    """Returns the surface a pad entry's rays are cast at, or the tier's own when it names none.

    The same shape as :func:`tactile_renderer`, one word over: a name the tier carries is the statement, and a name it
    does not is refused with the two it does rather than cast at something nobody implemented.

    Args:
        name: The entry's ``cast_at`` [-], or ``""``.

    Returns:
        The cast's name, which is one of :data:`~sensetwin.sensors.tactile_constants.PAD_CASTS`.

    Raises:
        ValueError: If no surface this tier casts at has that name.
    """
    wanted = str(name or "").strip() or PAD_CAST_COAT
    if wanted not in PAD_CASTS:
        raise ValueError(
            f"is not a surface a pad's rays can be cast at ({wanted!r}); this tier casts at {list(PAD_CASTS)} — its own "
            f"coat, or the model's shapes (`docs/sensors_and_calibration.md`)"
        )
    return wanted


def tactile_entity_name(name: str) -> str:
    """Returns the name of the scene entity a tactile entry is built as.

    The same two-names rule a camera has (``camera_<name>``): a task config declares ``pad_left`` and the scene carries
    ``tactile_pad_left``. The check is here because this is where a name becomes one — it reaches a config file as an
    entry name and a scene as an attribute.

    Args:
        name: The entry's own name [-].

    Returns:
        The scene entity name.

    Raises:
        ValueError: If the name is not an identifier, which would make the entity name one nothing can address.
    """
    text = str(name)
    if not text.isidentifier():
        raise ValueError(
            f"{text!r} is not a tactile sensor name: a pad is named by a word — letters, digits and underscores, not "
            f"starting with a digit — because the name becomes a scene entity (tactile_{text})"
        )
    return f"{TACTILE_ENTITY_PREFIX}{text}"


def pad_grid(entry: SensorCfg) -> PadGrid:
    """Returns the grid an entry photographs its pad on [-], with :class:`PadGrid`'s own value for every field it
    leaves out.

    The fallback is the camera's: a field of the mount left out keeps the tier's own, so a sheet states only what it
    changes. A field it *does* state is checked by :class:`PadGrid` itself, which is where a grid that could never be a
    sensor is refused.
    """
    defaults = PadGrid()
    return PadGrid(
        width=int(defaults.width if entry.width is None else entry.width),
        height=int(defaults.height if entry.height is None else entry.height),
        pixel_size=float(defaults.pixel_size if entry.pixel_size is None else entry.pixel_size),
        ray_start_level=float(defaults.ray_start_level if entry.ray_start_level is None else entry.ray_start_level),
        depth_clip=float(defaults.depth_clip if entry.depth_clip is None else entry.depth_clip),
        camera_level=float(defaults.camera_level if entry.camera_level is None else entry.camera_level),
    )


def pad_spec(entry: SensorCfg) -> PadSpec:
    """Returns the pad one entry declares [-]: the physics side of the same statement.

    Args:
        entry: A validated ``kind: tactile`` entry.

    Returns:
        The spec :mod:`deps.newton_pad` adds a body from and :class:`TactileSensor` reads.

    Raises:
        ValueError: If the entry names no asset or no body. A pad with no asset is a sensor with nothing to simulate,
            and a pad with no body is one the run would not move: both are statements an entry has to make, and the
            refusal names the field rather than failing later in the model. Or if it names an attachment this tier does
            not carry — :func:`~sensetwin.sensors.gel.add_gel_pad` refuses that too, at the model, but a *word* in a file
            is a statement about the file and is answered where the file is read. Or if it states a
            :attr:`~sensetwin.sensors.kinds.SensorCfg.gel_viscosity` that is not a positive number of pascal-seconds.
    """
    if not str(entry.pad or "").strip():
        raise ValueError(
            f"tactile sensor {entry.name!r} states no `pad`; a pad is an asset — a tetrahedral gel body and the three "
            f"index sets over it (`assets/pads`, `hardware/sensors/pad.py`)"
        )
    if not str(entry.bind or "").strip():
        raise ValueError(
            f"tactile sensor {entry.name!r} states no `bind`; a pad is glued to a body of the scene and follows it "
            f"(`panda_leftfinger`), which is what makes its reading a function of what the finger is touching"
        )
    attachment = str(getattr(entry, "attachment", "") or "").strip()
    if attachment and attachment not in PAD_ATTACHMENTS:
        raise ValueError(
            f"tactile sensor {entry.name!r} states attachment {attachment!r}; a pad is held by one of "
            f"{list(PAD_ATTACHMENTS)} (`sensetwin.sensors.gel.PAD_ATTACHMENTS`), and a name this tier does not carry is a "
            f"glue nothing writes, which reads as a gel that falls off its finger"
        )
    # **The material's own viscosity unless the entry states one**, and the entry states one because a *run* can need it,
    # in either of the two directions a gel is asked about. A **reading** needs it when what is read is a *settled* press:
    # at the gel's own the coat is still flowing when the press is taken, since the relaxation time is the viscosity over
    # the shear modulus. A **grasp** needs it because VBD adds the tet damping to the Hessian as a penalty of stiffness
    # ``k_damp / dt`` on one sub-step's change of metric, so a gel at the material's own is 600x its own elasticity over a
    # sub-step — a coat that cannot follow its frame, and an object that slides in the hand (`docs/sensors_and_calibration.md`).
    viscosity = None if entry.gel_viscosity is None else float(entry.gel_viscosity)
    if viscosity is not None and not (viscosity > 0.0 and np.isfinite(viscosity)):
        raise ValueError(
            f"tactile sensor {entry.name!r} states gel_viscosity {entry.gel_viscosity!r}; a viscosity is a positive, "
            f"finite number of pascal-seconds (`sensetwin.sensors.gel_material.GEL_VISCOSITY`), and one that is not is a "
            f"gel nothing can be said about rather than a stiffer or a softer one"
        )
    young = None if getattr(entry, "gel_young", None) is None else float(entry.gel_young)
    if young is not None and not (young > 0.0 and np.isfinite(young)):
        raise ValueError(f"tactile sensor {entry.name!r} states invalid gel_young {entry.gel_young!r}")
    pressure = (
        None
        if getattr(entry, "gel_contact_pressure", None) is None
        else float(entry.gel_contact_pressure)
    )
    if pressure is not None and not (pressure > 0.0 and np.isfinite(pressure)):
        raise ValueError(
            f"tactile sensor {entry.name!r} states invalid gel_contact_pressure {entry.gel_contact_pressure!r}"
        )
    if young is None and pressure is None:
        material = GelMaterial() if viscosity is None else GelMaterial(k_damp=viscosity)
    else:
        from sensetwin.sensors.tactile.gel_material import GEL_CONTACT_PRESSURE, GEL_VISCOSITY, GEL_YOUNG
        material = GelMaterial.from_young(
            young=GEL_YOUNG if young is None else young,
            k_damp=GEL_VISCOSITY if viscosity is None else viscosity,
            soft_contact_pressure=GEL_CONTACT_PRESSURE if pressure is None else pressure,
        )
    return PadSpec(
        name=entry.name,
        pad=str(entry.pad).strip(),
        bind=str(entry.bind).strip(),
        pos=tuple(float(v) for v in (entry.pos or ())),
        rot=tuple(float(v) for v in (entry.rot or ())),
        material=material,
        attachment=attachment,
    )


@dataclass
class TactileSensorData:
    """What one read of a pad holds: the deformed body, and where it was in the world.

    Deliberately the solver's output and not the renderer's: the vertices are what an *integrated* gel state is, and a
    depth plane, a normal or a colour is what a *renderer* makes of them (``docs/sensors_and_calibration.md``). A study that
    records this can draw the same trajectory through a second renderer; one that recorded the picture could not.
    """

    coat_points: torch.Tensor | None = None
    """Body vertex positions in the world [m], shape ``(num_instances, n_vertices, 3)``.

    The whole tet mesh and not only the coat, because the coat's own index set is a gather a renderer does once
    (``sensetwin.sensors.pad.coat_topology``) and the markers are on body vertices the coat does not name.
    """

    pad_frame: torch.Tensor | None = None
    """The pad's pose in the world [-], shape ``(num_instances, 7)``: position [m] then ``(x, y, z, w)`` quaternion."""


@configclass
class TactileSensorCfg(SensorBaseCfg):
    """The configuration of one tactile sensor: the pad it reads, the grid it photographs it on, and its name.

    A sensor config in the ordinary sense — the scene builds one entity per field that is one — with two differences: its
    ``prim_path`` is the **body** the pad is glued to rather than a prim the sensor owns, and every field is a *number or
    a name* rather than the tier's own value. That second one is not tidiness: a ``@configclass`` walks and deep-copies
    the object graph it is handed, and a nested ``PadSpec``/``PadGrid``/``PadRig`` is a graph it then has to validate on
    every later build — measured, the second environment in one process dies in ``configclass._validate`` with a
    ``RecursionError``. So a config holds what a *file* states and :class:`TactileSensor` resolves it once, which is the
    same split :class:`sensetwin.sensors.kinds.SensorCfg` makes for the same reason.
    """

    class_type: type | str = "{DIR}.tactile:TactileSensor"

    name: str = ""
    """The entry's own name [-], which is what the model's pad registry is keyed by."""

    pad: str = ""
    """The pad's asset, by name in ``assets/pads`` or by path."""

    bind: str = ""
    """The body the pad is glued to, by name."""

    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Where the pad's origin sits in that body's frame [m]; ``z = 0`` is the contact face, ``+z`` into the finger."""

    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    """How the pad is turned there, as ``(x, y, z, w)`` [-]; the quarter turn that lays a face on a jaw."""

    width: int | None = None
    """The pixel grid's width [px], or ``None`` for :class:`~sensetwin.sensors.pad.PadGrid`'s own."""

    height: int | None = None
    """The pixel grid's height [px], or ``None`` for the tier's own."""

    pixel_size: float | None = None
    """How much of the pad one pixel covers [m/px], or ``None`` for the tier's own."""

    ray_start_level: float | None = None
    """How far above the contact face a ray crosses [m], or ``None`` for the tier's own."""

    depth_clip: float | None = None
    """The deepest indentation a pad reads [m], or ``None`` for the tier's own."""

    camera_level: float | None = None
    """How far the pad's lens stands above its contact face [m], or ``None`` for the tier's own.

    The one grid field a picture is a function of rather than a resolution: it is what turns a marker's motion *toward*
    the lens into pixel motion (`sensetwin.sensors.pad.PadGrid.pixel_of`), so a sensor that states none is a height map
    with a grid drawn on it.
    """

    renderer: str = TACTILE_RENDERER_VBTS
    """The renderer this pad is drawn by [-]; one of :data:`TACTILE_RENDERERS`."""

    cast_at: str = PAD_CAST_COAT
    """What this pad's rays are cast at [-]; one of :data:`~sensetwin.sensors.tactile_constants.PAD_CASTS`.

    Its own coat, or the model's shapes — the object a camera inside the gel would see. The two are one sensor's
    alternatives rather than two sensors: the grid, the lens, the network and the picture are the same, and what changes
    is the surface the rays meet and therefore what the plane and the colour frame are made of (§14.9).
    """

    mlp: str = ""
    """The colour network's checkpoint, or ``""`` for a sensor that reads the depth plane alone.

    Empty by default because the file is **not in this repository**: Taccel's weights are a download, so a run that has
    them states the path and a run that does not still has a sensor (`docs/sensors_and_calibration.md`).
    """

    reference: str = ""
    """The rest-state photograph the network's answer is a residual against, or ``""`` likewise."""

    optical_backend: str = ""
    """Optional calibrated optical photometry backend (e.g. ``'taxim'`` for real XenseWS/GelSight Mini LUT)."""

    xense_serial: str = ""
    """Real hardware serial number (e.g. ``'OG000846'``, ``'OG001512'``) selecting per-unit Taxim calibration."""

    use_clean_bg: bool = False
    """Use clean scratch-free reference background image (e.g. ``0_clean.png`` for ``OG000846``) when available."""

    def grid(self) -> PadGrid:
        """Returns the grid this config states, over :class:`PadGrid`'s own values for the fields it leaves out."""
        defaults = PadGrid()
        return PadGrid(
            width=int(defaults.width if self.width is None else self.width),
            height=int(defaults.height if self.height is None else self.height),
            pixel_size=float(defaults.pixel_size if self.pixel_size is None else self.pixel_size),
            ray_start_level=float(
                defaults.ray_start_level if self.ray_start_level is None else self.ray_start_level
            ),
            depth_clip=float(defaults.depth_clip if self.depth_clip is None else self.depth_clip),
            camera_level=float(defaults.camera_level if self.camera_level is None else self.camera_level),
        )

    def spec(self) -> PadSpec:
        """Returns the pad this config states [-], as the value :mod:`deps.newton_pad` adds a body from."""
        return PadSpec(
            name=self.name,
            pad=self.pad,
            bind=self.bind,
            pos=tuple(float(v) for v in self.pos),
            rot=tuple(float(v) for v in self.rot),
        )
