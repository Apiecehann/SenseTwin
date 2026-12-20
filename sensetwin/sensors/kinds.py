"""What a sensor is, as a file states it: one entry, one registered kind, and the kind's own fields.

Every sensor a run builds is an entry in its task config's ``sensors:`` block (`docs/envs/README.md`), and this module is
what such an entry *is*. Three things, and no sensor:

* :class:`SensorCfg` — **the entry**: its own name, the kind it is, the role this run gives it, and the fields that kind
  declares. One class rather than one per kind, because a list of blocks is typed against **one** element class by
  Module 01's settings mechanism (``deps.settings._blocks``): a list whose entries were two classes with two field sets
  is a list the loader refuses ("its annotation names 2 block classes, so which one a mapping builds is not stated"). So
  every kind's fields live on this one entry, and :meth:`SensorCfg.__post_init__` is what makes the kind a rule — a field
  belonging to another kind is refused by name, and so is a role the kind does not offer.
* :class:`SensorKind` — **the row**: which fields an entry of this kind may state, which roles it offers, what scene
  field its entry becomes, and what Newton config it builds. A kind is code; a file *names* one, exactly as a file names
  a renderer (:mod:`sensetwin.sensors.renderers`) or a policy.
* :func:`sensor_kind` — the registry, assembled **lazily** because each kind's implementation sits with its subject: the
  camera kind in :mod:`sensetwin.sensors.camera`, the contact kind in :mod:`sensetwin.sensors.contact`. Both import this
  module for the vocabulary; this module asks for them only when a name is looked up, which is the one place a name has
  to become code (the same shape :mod:`sensetwin.sensors.appearance` uses to reach the camera tier).

**A kind owns its scene field's name, and that is a fact about the kind rather than about the run.** A camera's entry
becomes ``camera_<name>``, because that prefix is what the recording, the spec and every frame reader already address
(:func:`sensetwin.sensors.camera.camera_entity_name`); a contact entry's name *is* its scene entity. So the field a kind
writes is :meth:`SensorKind.field`, and the binder that writes it (:func:`tasks.kit.bind_sensors`) never spells one out.

**An entry states its own kind's fields, and a foreign one is refused rather than ignored.** The check is per *field* and
by *value*: a field another kind declares, set to something, is refused with both names in the message. A foreign field
set to that field's own default is indistinguishable from leaving it out — the loader passes only what a file stated —
and is therefore ignored, which is the one hole in this check and the reason the message says "states".
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping

__all__ = [
    "AUDIO_FIELDS",
    "CAMERA_FIELDS",
    "CONTACT_FIELDS",
    "ROLE_OBSERVE",
    "ROLE_RECORD",
    "ROLES",
    "SHARED_FIELDS",
    "TACTILE_FIELDS",
    "SensorCfg",
    "SensorKind",
    "kind_names",
    "sensor_kind",
]

ROLE_OBSERVE: str = "observe"
"""A sensor that is built, recorded, and put in the MDP as one observation group [-].

The camera kind's, and the reason the group exists: `tasks.cfg.SensorsCfg.observation` is derived from the entries that
state it (`docs/envs/README.md`).
"""

ROLE_RECORD: str = "record"
"""A sensor that is built and recorded and is **not** an observation [-]: a picture nothing is trained on is still one a
video and an analysis want, and it costs the observation's copy per step and not the render.
"""

ROLES: tuple[str, ...] = (ROLE_OBSERVE, ROLE_RECORD)
"""Every role any kind offers [-], in the order they are offered. A kind narrows this to its own."""

SHARED_FIELDS: tuple[str, ...] = ("name", "kind", "role")
"""What every entry states whatever kind it is [-]: its own name, the kind, and the role this run gives it."""

CAMERA_FIELDS: tuple[str, ...] = (
    "renderer",
    "bind",
    "frame",
    "eye",
    "lookat",
    "up",
    "projection",
    "fov_deg",
    "width",
    "height",
    "radial",
    "tangential",
    "polynomial",
    "angular_limit_deg",
    "clipping_range",
    "isp",
    "record_hdr",
    "update_period",
)
"""The fields a ``kind: camera`` entry states [-]: the backend it draws with, a whole mount (`docs/sensors/README.md`) and
its cadence.

``renderer`` is **which backend this one camera renders with**, and it is the one field here that may be left out: an
entry that states none renders with the run's own default (`tasks.cfg.SensorsCfg.renderer`), the way a lens field left
out falls back on the run-wide lens statement. ``bind`` and ``frame`` say what carries the camera and whose axes its
placement is in; ``eye``/``lookat``/``up`` are the placement itself; ``projection``/``fov_deg`` and the four distortion
fields are its lens; ``width``/``height`` are the grid it is sampled on; ``clipping_range`` is where its lens starts
seeing; ``update_period`` is how often it refreshes, left out for the kind's own answer
(:data:`sensetwin.sensors.camera.CAMERA_UPDATE_PERIOD`). A camera entry states **all** of the frame, placement and lens —
nothing is inherited — which is why those have no defaults that mean "the tier's own" (`docs/sensors/README.md`).
"""

CONTACT_FIELDS: tuple[str, ...] = ("bodies", "history_length", "force_threshold", "update_period")

AUDIO_FIELDS: tuple[str, ...] = (
    "renderer",
    "microphone_model",
    "microphone_overrides",
    "audio_material",
    "audio_mechanism",
    "audio_prompt",
    "sample_rate",
    "n_mels",
    "bind",
    "pos",
    "rot",
    "update_period",
)
"""Audio fields: acoustics, online Log-Mel settings and placed-microphone
pose.
"""
"""The fields a ``kind: contact`` entry states [-]: which bodies it senses, and how (`sensetwin.sensors.contact`).

``bodies`` is a body-name expression relative to the robot, not a prim path: a prim path would tie the signal to a path
the asset cache owns (`docs/sensors/README.md`).
"""

TACTILE_FIELDS: tuple[str, ...] = (
    "renderer",
    "cast_at",
    "bind",
    "pad",
    "pos",
    "rot",
    "attachment",
    "gel_viscosity",
    "gel_young",
    "gel_contact_pressure",
    "width",
    "height",
    "pixel_size",
    "ray_start_level",
    "depth_clip",
    "camera_level",
    "mlp",
    "reference",
    "optical_backend",
    "xense_serial",
    "use_clean_bg",
    "update_period",
)
"""The fields a ``kind: tactile`` entry states [-]: the renderer, the surface its rays are cast at, the body the pad is
glued to, the asset, the placement and the grid.

``cast_at`` is **what those rays meet**, one of
:data:`~sensetwin.sensors.tactile_constants.PAD_CASTS`: the pad's own coat, which is the tier's own and every number in
`docs/sensors/README.md`, or the model's shapes, which is the object a
camera standing inside the gel would see. It
is the field that decides the *resolution* of a plane and of a colour frame made from it — the coat is an asset with 43
cast vertices on a 400 px picture, and a shape is at the object's own — so it is a statement about the sensor and not a
flag on whichever tool draws it.

``bind`` and ``pad`` are what make a pad — a body to follow and an asset to be — and ``pos``/``rot`` place the pad in
that body's own frame, which is the frame a link's geometry is authored in. ``attachment`` is **how the pad is held
there** (`sensetwin.sensors.gel.PAD_ATTACHMENTS`), the third such word in this entry and the one with no default of its
own: an entry that leaves it out gets the tier's own, which is the **anchored** glue, because a pad on a finger is glued to
it (`sensetwin.sensors.gel_attachment.pad_attachment`, `docs/sensors/README.md`). The **pin** is the other one, and it is
what `docs/sensors/README.md`'s numbers were measured with. ``gel_viscosity`` is the one **material** number an entry may
state [Pa s] — the tet viscosity its gel is built with, left out for the gel's own
(:data:`sensetwin.sensors.gel_material.GEL_VISCOSITY`) — because the two answer different runs: a scene whose reading is a
*settled* press states a smaller one, since at the gel's own viscosity the coat is still flowing when the reading is taken,
and a scene that **carries** an object states one because a coat whose damping penalty dominates its own elasticity cannot
follow its frame and lets the object slide (`sensetwin.sensors.tactile.pad_spec`, `docs/sensors/README.md`). ``renderer``
is **which renderer draws this
pad** (`sensetwin.sensors.tactile.TACTILE_RENDERERS`), the same word and the same rule as a camera's backend: a name is
the statement and the tier's table says what the name means. ``width``/``height`` are the pixel grid it is photographed
on; ``pixel_size``, ``ray_start_level``, ``depth_clip`` and ``camera_level`` are its optics — the last being where the
lens stands above the contact face, which is what makes the rays a camera's rather than a raster's
(`docs/sensors/README.md`). ``mlp`` and ``reference`` are the colour network's two files, which are **not in this
repository**, so an entry that leaves them out has a depth-plane sensor and not a broken one. ``update_period`` is the
cadence every sensor states, and what *nothing stated* means is each kind's own answer — and for the two kinds here that
answer is the same one: a camera and a pad are both *read* rather than rendered, so both state **none**
(:data:`sensetwin.sensors.camera.CAMERA_UPDATE_PERIOD`, :data:`sensetwin.sensors.tactile.PAD_UPDATE_PERIOD`). The run's
own cadence is what the run reads at, which is not a schedule either kind keeps.

**Five of these are a camera's fields too, and that is the vocabulary rather than a collision**: a sensor is bolted to a
``bind``, drawn by a ``renderer``, sampled on a ``width`` x ``height`` grid, and refreshed every ``update_period``,
whichever kind it is. What each kind adds is what it is *of* — a mount and a lens, a body expression, or a pad asset and
its optics. Two of the five are not even the same kind of thing on both sides: a camera's ``bind`` is a scene entity and a
pad's is a body name (`SensorKind.bind_frame`), and a camera's ``renderer`` is a backend handed rays while a pad's is a
cast this tier owns — at its own coat, or at the model's shapes when the entry says so (``cast_at``, §14.9).
"""


def _stated(value: Any) -> bool:
    """Whether a field holds a statement rather than the value its class declares [-].

    A ``None``, an empty string or sequence, and a zero or a ``False`` are all "nothing was said", because those are the
    defaults the entry declares. A foreign field set to its own default is therefore let through: the loader passes only
    what a file stated, so the two are the same object and this cannot tell them apart (see the module docstring).
    """
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, (str, bytes, tuple, list, dict, set)):
        return bool(value)
    return True


class SensorKind:
    """One kind of sensor: the fields it declares, the roles it offers, and what an entry of it becomes.

    A subclass per kind, with the implementation beside its subject (:mod:`sensetwin.sensors.camera`,
    :mod:`sensetwin.sensors.contact`) and one instance registered in :func:`sensor_kind`. What the rest of the framework
    asks a kind is three questions, and they are the three methods here.
    """

    name: str = ""
    """The kind's name [-]: what a file writes as ``kind:``. Registered in :func:`sensor_kind`."""

    fields: tuple[str, ...] = ()
    """The fields an entry of this kind may state [-]; a field of another kind is refused by name."""

    roles: tuple[str, ...] = ()
    """The roles this kind offers [-], or ``()`` for a kind a study cannot decline.

    An empty tuple is not an omission: it is a kind a run **always** builds when it is declared, because what it senses
    is read by something other than a policy's observation — the contact sensor's jaw forces are the controller's grip
    check. A role stated for such a kind is refused by name rather than ignored.
    """

    def bind_frame(self) -> bool:
        """Whether this kind's ``bind`` names a **frame of the scene** rather than something inside one [-].

        The one thing the binder cannot know about a field two kinds share: ``bind`` is "what the sensor is bolted to"
        for both, and what that *is* differs — a camera's is a prim path to an entity the scene carries, which is
        checkable before a scene is built, while a tactile sensor's is a **body name**, which only the built model has.
        So the kind answers, and the binder resolves a bind only where the answer is yes; a kind that says no has its
        bind checked where it becomes one (the pads' own ``MODEL_INIT`` window, ``deps.newton_pad``).
        """
        return False

    def frames(self, sensor: Any) -> Any:
        """Returns this kind's per-step read as the frame a recording stores.

        What a *run* logs for a view of this kind, once per control step: a
        camera answers a mapping of requested products, and a pad answers one
        rgb picture of its own
        (:func:`sensetwin.sensors.tactile.pad_picture`). The read belongs to the kind because the kind is what a sensor
        *is*, so a caller resolves a view to its entity (:meth:`field`) and to its frame through the same row.

        A kind that offers no role is never a frame view — a contact sensor is the controller's grip check and nothing
        records it — so it leaves this as it is. A kind added later states its own read here rather than being branched
        on in the runner, which is the rule the whole registry exists for.
        """
        raise NotImplementedError

    def field(self, name: str) -> str:
        """Returns the scene field one entry of this kind becomes, for the sensor's own name.

        Args:
            name: The entry's name [-].

        Returns:
            The scene field name; a scene field *is* an entity to Isaac Lab, so this is what ``setattr`` writes.

        Raises:
            ValueError: If the kind's own naming rules refuse the name, which is where a name that cannot be a prim
                path segment is caught (before a scene is built rather than while one is).
        """
        raise NotImplementedError

    def build(self, entry: SensorCfg, **context: Any) -> Any:
        """Returns the Newton config this entry becomes, ready to be written into a scene.

        Args:
            entry: The entry to build from, already validated against this kind.
            **context: What the run states run-wide and the kind may read — the run's ``update_period`` and, for a
                camera, its renderer and the run-wide lens statement.

        Returns:
            The scene entity's config.

        Raises:
            ValueError: If the entry does not state everything this kind needs — the check that cannot live in
                :meth:`SensorCfg.__post_init__` because part of what a camera needs may come from the run-wide
                statement instead of the entry.
        """
        raise NotImplementedError


def _registry() -> dict[str, SensorKind]:
    """Returns every registered kind, keyed by name [-].

    Imported here rather than at module scope because each kind's implementation is in the module that owns its subject,
    and those modules import this one for the vocabulary: the ask is made when a file's ``kind:`` is resolved, which is
    after both have been imported.
    """
    from sensetwin.sensors.audio.audio_sensor import AUDIO_KIND
    from sensetwin.sensors.vision.camera import CAMERA_KIND
    from sensetwin.sensors.tactile.contact import CONTACT_KIND
    from sensetwin.sensors.tactile.tactile import TACTILE_KIND

    return {kind.name: kind for kind in (AUDIO_KIND, CAMERA_KIND, CONTACT_KIND, TACTILE_KIND)}


def sensor_kind(name: str) -> SensorKind:
    """Returns the kind a name stands for, or refuses it.

    The registry, and the one place a name becomes code.

    Args:
        name: The kind's name, as an entry states it.

    Returns:
        The kind.

    Raises:
        ValueError: If no kind has that name. The message names the kinds there are, so a misspelt kind is a message
            rather than a sensor a scene quietly does not have.
    """
    kinds = _registry()
    found = kinds.get(str(name))
    if found is None:
        raise ValueError(
            f"is not a kind of sensor ({name!r}); the kinds this framework registers are {sorted(kinds)}. A kind is "
            f"code and a file names one (`hardware/sensors/kinds.py`)"
        )
    return found


def kind_names() -> tuple[str, ...]:
    """Returns the names of every registered kind [-], for a caller that lists what a file may say."""
    return tuple(sorted(_registry()))


@dataclass(frozen=True, slots=True)
class SensorCfg:
    """One sensor, as a file states it: which sensor it is, what kind, what role, and the kind's own fields.

    **This is the block a task config's ``sensors.entries`` is a list of** (`docs/envs/README.md`), and it is a plain
    frozen dataclass rather than a ``@configclass`` for the reason every other entry block in this repository is
    (`policy.encoders.EncoderCfg`): a field of such a list is stated entry by entry, and the settings mechanism reads
    each entry as a whole block — the fields a file *has* to state are the fields the class declares no value for.

    **``name`` and ``kind`` are the two it has to state**, and each is what makes the entry a statement: a name is what
    a scene entity, half a prim path and a data key are made of, and a kind is what says which of the remaining fields
    mean anything. ``role`` is the third of :data:`SHARED_FIELDS` and is optional: left out, the entry keeps the role
    its kind builds with, which for a camera is :data:`ROLE_RECORD` — built and recorded, not an observation.

    Attributes:
        name: The sensor's own name [-]. Required: it is the scene entity, half a prim path and the key a reader asks
            for, so it is checked as a name here rather than where it becomes one.
        kind: The kind's registered name [-]. Required, and refused by name if no kind carries it.
        role: What this run does with the sensor, one of the roles :attr:`kind` offers, or ``""`` for the kind's own
            default. A role the kind does not offer is refused — including any role at all on a kind that offers none.
        renderer: The implementation this sensor is drawn by [-]: one of
            :data:`sensetwin.sensors.renderers.RENDERER_TYPES` for a camera,
            :data:`sensetwin.sensors.tactile.TACTILE_RENDERERS` for a pad, or
            :data:`sensetwin.sensors.audio.audio_sensor.AUDIO_RENDERERS` for
            a microphone's offline strategy. Empty means the run's own for a
            camera (``tasks.cfg.SensorsCfg.renderer``), the tier's only one for
            a pad, and ``worldsonus`` for audio. Two cameras of one run may
            name different backends and are then drawn in the same process,
            which makes one view a tracer frame and another an RTX one
            (``docs/sensors/README.md``).
        bind: What the sensor is bolted to, as a prim path within one environment or ``"world"`` for a camera, and as a
            **body name** for a tactile sensor, whose pad follows it; see
            :attr:`sensetwin.sensors.camera.CameraMount.bind`.
        cast_at: What a tactile sensor's rays are cast at [-], one of
            :data:`sensetwin.sensors.tactile_constants.PAD_CASTS`, or ``""`` for the tier's own — the pad's coat. ``""``
            is also how a camera leaves it, which is a field of another kind and therefore refused if it is stated.
        frame: Whose axes the placement is in, one of :data:`sensetwin.sensors.camera.FRAMES`.
        eye: The optical centre in :attr:`frame` [m].
        lookat: A point on the optical axis in :attr:`frame` [m]; the view direction is ``lookat - eye``.
        up: The image's up direction in :attr:`frame` [-], orthogonalised against the view direction.
        projection: The projection to draw through, one of :data:`sensetwin.sensors.lens.PROJECTION_MODES`.
        fov_deg: The horizontal field of view [deg], which the focal length is solved for.
        width: Image width [px]; the pad's pixel grid for a tactile sensor.
        height: Image height [px]; the pad's pixel grid for a tactile sensor.
        radial: Brown-Conrady radial coefficients ``(k1, k2, k3)``.
        tangential: Brown-Conrady tangential coefficients ``(p1, p2)``.
        polynomial: Kannala-Brandt angular coefficients ``(k1..k4)``, for the fisheye modes only.
        angular_limit_deg: The widest angle from the optical axis this lens is modelled for [deg].
        clipping_range: The near and far planes of this camera's lens [m]; empty for the tier's own.
        isp: How this camera applies IsaacLab PPISP: empty for disabled, a
            USD discovery mode, an explicit
            :class:`isaaclab_ppisp.PpispCfg`, or its file-compatible
            mapping.
        record_hdr: Whether to keep this camera's float32 pre-ISP HDR image
            as an RRD diagnostic.
        bodies: Body-name expression the contact sensor senses, relative to the robot.
        history_length: Frames of contact-force history to keep [-].
        force_threshold: Force below which a contact is treated as no contact [N], or ``None`` for the raw force.
        pad: The gel pad's asset, by name in ``assets/pads`` or by path; see :class:`sensetwin.sensors.gel.PadSpec`.
        pos: Where a tactile sensor's pad sits in the frame of the body it is glued to [m].
        rot: How that pad is turned there, as ``(x, y, z, w)`` [-].
        attachment: How that pad is held to that body [-], one of
            :data:`sensetwin.sensors.gel.PAD_ATTACHMENTS`, or ``""`` for the tier's own; see
            :class:`sensetwin.sensors.gel.PadSpec`.
        gel_viscosity: The viscosity the pad's gel is built with [Pa s], or ``None`` for the material's own
            (:data:`sensetwin.sensors.gel_material.GEL_VISCOSITY`); see :func:`sensetwin.sensors.tactile.pad_spec`. A scene
            states one when it reads a settled press, or when it *carries* what the pad meets.
        pixel_size: How much of the pad one pixel of a tactile image covers [m/px], or ``None`` for the tier's own.
        ray_start_level: How far above the contact face a pad's rays cross [m], or ``None`` for the tier's own.
        depth_clip: The deepest indentation a pad reads [m], or ``None`` for the tier's own.
        camera_level: How far a pad's lens stands above its contact face [m], or ``None`` for the tier's own.
        mlp: The colour network's checkpoint for a pad, or ``""`` for a sensor that reads the depth plane alone.
        reference: The rest-state photograph that network is a residual against, or ``""`` likewise.
        update_period: How often the sensor refreshes [s], or ``None`` for the kind's own cadence.
    """

    name: str
    kind: str
    role: str = ""
    renderer: str = ""
    cast_at: str = ""
    bind: str = ""
    frame: str = ""
    eye: tuple[float, ...] = ()
    lookat: tuple[float, ...] = ()
    up: tuple[float, ...] = ()
    projection: str | None = None
    fov_deg: float | None = None
    width: int | None = None
    height: int | None = None
    radial: tuple[float, ...] = ()
    tangential: tuple[float, ...] = ()
    polynomial: tuple[float, ...] = ()
    angular_limit_deg: float | None = None
    clipping_range: tuple[float, ...] = ()
    isp: Mapping[str, Any] | str | None = None
    record_hdr: bool = False
    bodies: str = ""
    history_length: int = 0
    force_threshold: float | None = None
    pad: str = ""
    pos: tuple[float, ...] = ()
    rot: tuple[float, ...] = ()
    attachment: str = ""
    gel_viscosity: float | None = None
    gel_young: float | None = None
    gel_contact_pressure: float | None = None
    pixel_size: float | None = None
    ray_start_level: float | None = None
    depth_clip: float | None = None
    camera_level: float | None = None
    mlp: str = ""
    reference: str = ""
    optical_backend: str = ""
    xense_serial: str = ""
    use_clean_bg: bool = False
    microphone_model: str = ""
    microphone_overrides: dict[str, Any] | None = None
    audio_material: str = ""
    audio_mechanism: str = ""
    audio_prompt: str = ""
    sample_rate: int | None = None
    n_mels: int | None = None
    update_period: float | None = None

    def __post_init__(self) -> None:
        """Refuses an entry that is not a name, not a kind, or not this kind's own statement.

        Raises:
            ValueError: If :attr:`name` is not a name, :attr:`kind` is not a registered kind, :attr:`role` is not one the
                kind offers, or the entry states a field that belongs to another kind. Raised here rather than where the
                sensor is built because a file is read as a *list of entries* long before a scene exists, and the loader
                turns this into the entry's own index in the file.
        """
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("a sensor entry states its own name (`name`): it is a scene entity and half a prim path")
        if self.name != self.name.strip() or any(char in self.name for char in " /"):
            raise ValueError(
                f"is not a sensor name ({self.name!r}); a name is one word, because it becomes a scene entity and half "
                f"of a prim path"
            )
        kind = sensor_kind(self.kind)
        if self.role and self.role not in kind.roles:
            raise ValueError(
                f"states the role {self.role!r}, and a {kind.name} sensor offers "
                f"{list(kind.roles) if kind.roles else 'none'}; a kind that offers none is built because it was "
                f"declared, not because a study asked for it"
            )
        foreign = [
            field.name
            for field in fields(self)
            if field.name not in SHARED_FIELDS
            and field.name not in kind.fields
            and _stated(getattr(self, field.name))
        ]
        if foreign:
            raise ValueError(
                f"is a {kind.name} sensor and states {', '.join(foreign)}, which a {kind.name} sensor has no field for "
                f"(its fields are {list(kind.fields)}); a field of another kind is a statement about a sensor this is "
                f"not"
            )

    def kind_row(self) -> SensorKind:
        """Returns the kind this entry is, as the registry holds it."""
        return sensor_kind(self.kind)

    @classmethod
    def from_statement(cls, name: str, kind: str, statement: Mapping[str, Any]) -> "SensorCfg":
        """Returns the entry a manifest's own statement of a sensor describes — the inverse of ``stated_mount``.

        A run writes what each camera *was* into its task spec (``tasks.spec.stated_mount``, one mapping per view), and
        that statement is the only thing a reader of the recording has: the sheet is not in the file. So this rebuilds an
        entry from it, which is what lets a tool place a camera a later run never configured
        (``tools/track_from_recording.py``, ``tools/render_video.py``) — a camera this machine does not have is still the
        camera the pixels were drawn with.

        Two conventions of the statement are undone here, because they are the manifest's and not the entry's: a
        sequence arrives as a JSON list and the entry's own fields are tuples, and a ``null`` on :attr:`bind`/
        :attr:`frame` is how the manifest writes "nothing stated" where the entry's default is ``""``. A field the
        statement leaves out stays at its own default — that is how "the tier's own near plane" survives the round trip.

        Args:
            name: The sensor's name, which the statement does not carry (it is the mapping's key).
            kind: The kind's registered name, likewise not in the statement.
            statement: One sensor's statement, as a manifest holds it.

        Returns:
            The entry, validated by :meth:`__post_init__` like any other — so a statement that names another kind's
            field is refused rather than half-read.
        """
        fields: dict[str, Any] = {}
        for field, value in statement.items():
            if not isinstance(field, str):
                continue
            if value is None and field in ("bind", "frame"):
                value = ""
            fields[field] = tuple(value) if isinstance(value, list) else value
        return cls(name=name, kind=kind, **fields)

    def stated(self) -> tuple[str, ...]:
        """Returns the kind's fields this entry states something for [-], in the kind's own order.

        What a manifest records and what a builder reads: a field left at its default is absent, which is what makes "the
        tier's own near plane" and "the value the class declares" the same statement.
        """
        kind = self.kind_row()
        return tuple(name for name in kind.fields if _stated(getattr(self, name)))
