"""The appearance *statement*: what a run may vary, and what is refused before a scene exists.

Every class here is a key a task config or a config file may set, and :meth:`AppearanceCfg.verify` is the one place
those settings are refused. It is separate from the draws in :mod:`tasks.appearance_draw` because a statement is read
while the config is built and a draw only when an episode is reset; ``tasks/appearance.py`` re-exports both halves.
"""

from __future__ import annotations

import math
from pathlib import Path

from sensetwin.sim.backends import configclass
from sensetwin.sensors.vision.appearance import LIGHT_KINDS, MAP_PATTERNS

LIGHT_RESAMPLE_MODES: tuple[str, ...] = ("run", "wave")
"""When a rig is re-drawn [-].

``"wave"`` re-draws it when **environment 0** is reset, which is once per flight of trials — the runner opens a wave by
resetting one environment at a time, so the leader's reset is the moment the scene's lighting becomes this wave's — and
``"run"`` draws it once, at the first reset, and holds it for the whole run. The two are different datasets: one
lighting per episode against one lighting per collection.
"""

_AIM_MODES: tuple[str, ...] = ("held", "centre")
"""What a spot's facing does once its position has been drawn [-]: keep the stated direction, or aim at the aim point."""

_MAX_DIRECTION_DEG: float = 180.0
"""The half-angle a cone draw is refused at or past [deg]: at 180 degrees every direction is drawn and none is stated."""

_MIN_SKY_SEGMENTS: int = 4
"""The fewest latitude bands a sky ball may be built with [-]. Below this an equirectangular map reads as facets.

The mechanism refuses it too (``deps.newton_sky``); it is refused **here** as well because a config that cannot be drawn
should cost a message while it is being built rather than a scene build.
"""


def paint_entries(*bodies: str) -> dict[str, "PaintCfg"]:
    """Returns one paint entry per body, all inert.

    The keys a config file may address are the ones a **class body** declares — a file merges into the declared mapping
    and a key that is not in it is refused — so a family names its own objects where it declares its scene, and this is
    that statement with the ranges left at zero.

    Args:
        bodies: Case-insensitive substrings of the shape labels to paint, e.g. ``"Cup_"``.

    Returns:
        Body expression to an inert :class:`PaintCfg`.
    """
    return {body: PaintCfg() for body in bodies}


def texture_entries(*bodies: str) -> dict[str, "TextureCfg"]:
    """Returns one texture entry per body, all **held**: the map that is already there.

    The counterpart of :func:`paint_entries`, and held rather than zeroed for a reason paint does not have: a body can
    only wear a map if the scene gave it a surface, and a scene carries the painted object only when a config asks. A
    held entry asks for nothing, so it matches nothing and refuses nothing, which is what lets a family declare the key a
    file may set whether or not the object is in the scene it is building.

    Args:
        bodies: Case-insensitive substrings of the shape labels to map, e.g. ``"Vase"``.

    Returns:
        Body expression to a held :class:`TextureCfg`.
    """
    return {body: TextureCfg() for body in bodies}


@configclass
class LightDrawCfg:
    """What one light's per-episode draw may vary, and what it holds.

    Every field is a **range**, and a zero range is a held value: with all of them zero the light is exactly as stated,
    which is what makes an untouched :class:`AppearanceCfg` inert.

    Attributes:
        position: Half-range of the uniform draw on each axis about the light's stated position [m], as
            ``(x, y, z)``. A spot's alone — see :attr:`LightCfg.kind`.
        direction_deg: Half-angle of the cone the facing is drawn in, about the stated direction [deg], uniform over
            the cone's solid angle. Zero holds the stated direction.
        aim: What the facing does *after* the position draw: ``"held"`` keeps the stated (or cone-drawn) direction, and
            ``"centre"`` re-aims the light at :attr:`LightingCfg.aim_point`, which is the "the lamp moves but always
            points at the workspace" case. ``"centre"`` needs a position to aim *from*, so it is a spot's.
        chance: The probability the light is on in an episode [-], in ``[0, 1]``. The tracer has no intensity, so this is
            the rig's level control: what it randomises is how many lights an episode is lit by. **Named** ``chance``
            and not ``on`` because YAML 1.1 — which is what the config-file reader parses — resolves ``on``, ``off``,
            ``yes`` and ``no`` as booleans, so a key by that name could never be set from a file.
    """

    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction_deg: float = 0.0
    aim: str = "held"
    chance: float = 1.0


@configclass
class LightCfg:
    """One light of a rig: what it is, where it is, which way it points, and what an episode may vary.

    Attributes:
        kind: One of :data:`sensetwin.sensors.appearance.LIGHT_KINDS`. A ``"directional"`` light is parallel rays — a
            direction, and nothing else: it is one entry for the whole scene and reads the same in every environment. A
            ``"spot"`` is a cone about its direction, positioned in the world, written **once per environment** in that
            environment's own frame, so each environment is lit by its own lamp.
        direction: The way the light **points** [-], e.g. ``(-1, 1, -1)`` is down, back and away — the renderer's own
            default light, and therefore the frame every measurement before this module was taken under. Normalised when
            it is written, and refused if it is the zero vector.
        position: Where the light is [m], in the **environment's** frame, e.g. ``(0.5, 0.0, 1.6)`` is 1.6 m above the
            middle of the table. A spot's alone.
        draw: What an episode may vary about this light; see :class:`LightDrawCfg`.
    """

    kind: str = "directional"
    direction: tuple[float, float, float] = (-1.0, 1.0, -1.0)
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    draw: LightDrawCfg = LightDrawCfg()


@configclass
class LightingCfg:
    """The rig a scene is lit by, and when it is resampled.

    ``enabled`` is off by default and that is the load-bearing default: with it off the rig is **not written at all**,
    so the renderer keeps its own single default light and every frame is the one this task has always drawn. Turning it
    on replaces that light with the rig below.

    Attributes:
        enabled: Whether this run lights its scene from this rig [-]. Off means the renderer's own light, untouched.
        mode: When the rig is re-drawn [-]; one of :data:`LIGHT_RESAMPLE_MODES`.
        aim_point: The point a light with ``aim="centre"`` is aimed at [m], in the **environment's** frame, e.g.
            ``(0.5, 0.0, 0.0)`` is the middle of the table surface.
        lights: The rig, keyed by name [-]. The keys are what a config file addresses
            (``lighting: {lights: {key: {draw: {direction_deg: 30}}}}``), and each key becomes one light's worth of
            entries: a directional light contributes one to the tracer's arrays, a spot contributes one per environment.
    """

    enabled: bool = False
    mode: str = "wave"
    aim_point: tuple[float, float, float] = (0.5, 0.0, 0.0)
    lights: dict[str, LightCfg] = {
        # The renderer's own light, as a stated one: the frame every measurement in this repository was taken under,
        # with the direction it arrives from free to wander. It is the only light on by default because the tracer has
        # no intensity: a second one adds to the first and clips (docs/envs/appearance.md).
        "key": LightCfg(kind="directional", direction=(-1.0, 1.0, -1.0), draw=LightDrawCfg(direction_deg=25.0)),
        # A lamp over the table that moves and keeps pointing at the workspace. It ships off, so that turning the rig on
        # states one light's worth of level; `chance: 1.0` with the key's `chance: 0.0` is the lamp-only scene.
        "lamp": LightCfg(
            kind="spot",
            direction=(0.0, 0.0, -1.0),
            position=(0.5, 0.0, 1.6),
            draw=LightDrawCfg(position=(0.15, 0.15, 0.15), aim="centre", chance=0.0),
        ),
    }


@configclass
class PaintCfg:
    """What an episode may vary about one body's paint, as ranges about the colour it was built with.

    The colour a shape is built with is a ``primvars:displayColor`` (``deps.visual``), and its row in the model is that
    colour **sRGB-encoded**. The draw happens in the linear space the colour means: the row is decoded, jittered in
    hue/saturation/value, and encoded back — so a value range is a linear brightness range and not a gamma accident.

    Attributes:
        hue_deg: Half-range of the hue offset drawn for the body [deg], in ``[0, 360)``. Zero holds the hue.
        saturation: Half-range of the **multiplicative** draw on the saturation [-], in ``[0, 1)``: ``0.25`` draws a
            factor in ``[0.75, 1.25]``. Zero holds it.
        value: Half-range of the multiplicative draw on the value (the linear brightness) [-], in ``[0, 1)``. Zero
            holds it.
    """

    hue_deg: float = 0.0
    saturation: float = 0.0
    value: float = 0.0

    def held(self) -> bool:
        """Whether this entry draws nothing, i.e. every range is zero."""
        return self.hue_deg == 0.0 and self.saturation == 0.0 and self.value == 0.0


@configclass
class TextureCfg:
    """What an episode may vary about one body's **surface map** — the pattern over its colour.

    The tracer multiplies a map into a shape's colour row rather than replacing it
    (``docs/envs/appearance.md``), so this is the *pattern* half of a body's look and :class:`PaintCfg` is the colour half:
    a body whose paint is drawn red and whose map is drawn checkered is a red checkered body, and the two draws compose
    because they act on different arrays.

    A map needs somewhere to land — a mesh with per-vertex UVs — so this is only statable on a body whose asset carries
    one. Every primitive the task builds is flat, and the scene's painted object is the object that is not.

    Attributes:
        pattern: The map the body draws, one of :data:`sensetwin.sensors.appearance.MAP_PATTERNS` [-]: ``"asset"`` for the
            map the body's own asset binds, or a generated one.
        chance: The probability the body wears the drawn map rather than the one its asset binds [-], in ``[0, 1]``. The
            level control, as it is for a light: at ``1`` every episode draws it, below it some keep the asset's.
        repeat: The UV tiling of that map, ``(u, v)`` [-]: how many times it repeats across the surface. It is the whole
            of what the tracer reads about a map's placement — its texture data holds the image and this factor, with no
            offset and no rotation — so tiling is the one placement this can draw.
        repeat_jitter: Half-range of a **multiplicative** draw on each tiling factor [-], in ``[0, 1)``: ``0.25`` draws
            a factor in ``[0.75, 1.25]`` per axis. Zero holds the stated tiling.
        size: Edge of a generated map [px], at least 2. Ignored by ``pattern="asset"``.
        squares: Squares, or bands, across a generated pattern [-], at least 1. Ignored by ``"asset"`` and ``"gradient"``.
    """

    pattern: str = "asset"
    chance: float = 1.0
    repeat: tuple[float, float] = (1.0, 1.0)
    repeat_jitter: float = 0.0
    size: int = 64
    squares: int = 8

    def held(self) -> bool:
        """Whether this entry draws nothing: the body always wears the map its own asset binds, untiled.

        ``pattern="asset"`` with no tiling draw is the identity statement — it asks for the map that is already there —
        and it is the one entry that can be declared and be inert, which is what lets a family declare its painted object
        without consuming randomness.
        """
        return (
            self.pattern == "asset"
            and float(self.chance) >= 1.0
            and tuple(float(value) for value in self.repeat) == (1.0, 1.0)
            and float(self.repeat_jitter) == 0.0
        )


@configclass
class SkyCfg:
    """The ball a scene is wrapped in: an environment behind everything, instead of a void.

    A frame's background is not a light and not a surface, so it is stated on its own rather than as one of the two
    draws. It is **the one statement here that is not per episode and not per environment**: the ball is a single shape
    of the scene, so what it looks like is the scene's, like the rig's, and a run varies it per collection rather than
    per episode. ``docs/envs/appearance.md`` is the statement and its refusals; the mechanism is ``docs/envs/appearance.md``.

    Attributes:
        image: Path to an **equirectangular** image the ball wears — the map's first row at the zenith, its left edge at
            the world's ``+x`` and its v axis running down — or ``None`` for a ball that wears none, which the tracer
            draws as the ball's own colour, a flat sky. Bound when the scene is built (``deps.newton_sky``), so the
            renderer loads it once with the scene instead of once per episode.
        radius: How far away the ball stands [m]. A sky box is properly something at infinity, so this wants to be far
            past the scene, and it is **refused if it does not enclose the scene's own bodies** — a ray that leaves the
            ball is a miss rather than a sky. What a finite radius costs is a camera away from the ball's centre seeing
            the map turned by its own offset over the radius: 50 m holds a 2 m offset under 2.3 degrees.
        segments: Latitude bands from pole to pole [-]. The ball is ``4 * segments ** 2`` triangles and the longitudes
            are twice the latitudes, so an equirectangular map's texels stay close to square; below 4 the map reads as
            facets, which is refused.
    """

    image: str | None = None
    radius: float = 50.0
    segments: int = 32


@configclass
class AppearanceCfg:
    """The appearance statement of a task config: the light rig, and the paint of the bodies it names.

    Attributes:
        lighting: The rig, and when it is resampled; see :class:`LightingCfg`.
        paint: One :class:`PaintCfg` per body to paint, keyed by a **case-insensitive substring of the shape's label**
            [-], the matching the contact callbacks use (``deps.newton_contact._select_shapes``). The keys are the
            family's: the shared kit declares the table it builds and each family declares its own objects, because a
            config file can set a declared entry's ranges and cannot add one.
        texture: One :class:`TextureCfg` per body to map, keyed the same way as :attr:`paint` [-]. Separate from paint
            because the two act on separate arrays — the row is a colour and the map is a pattern over it — and because a
            body can be one and not the other: only a mesh that carries UVs can wear a map at all.
        sky: The ball the scene is wrapped in, or ``None`` for a scene with no environment behind it; see
            :class:`SkyCfg`. The one setting here that is neither per episode nor per environment, because the ball is
            one shape of the scene.
    """

    lighting: LightingCfg = LightingCfg()
    paint: dict[str, PaintCfg] = {}
    texture: dict[str, TextureCfg] = {}
    sky: SkyCfg | None = None

    def stated(self) -> bool:
        """Whether this config asks for anything at all [-].

        The environment's own skip: with nothing stated it draws nothing, so a task that does not use this feature
        consumes no randomness and its resets are byte-for-byte the ones it had before. Checked rather than assumed
        because "every range is zero" is a property of the defaults and not of a class.

        A sky counts as stated even with no map: a flat ball is still a background the frame did not have.
        """
        if self.lighting.enabled or self.sky is not None:
            return True
        if any(not entry.held() for entry in self.paint.values()):
            return True
        return any(not entry.held() for entry in self.texture.values())

    def verify(self) -> None:
        """Refuses a statement the tracer could not shade with, at config time rather than at the first frame.

        Called by :meth:`tasks.cfg.ManipulationTaskCfg.__post_init__`, i.e. while the config is being built: a light
        whose settings disagree with its own kind is a mistake in the *statement*, and it is cheaper to hear about it
        before a scene exists. Every refusal names the light and the field.

        Raises:
            ValueError: For an unknown light kind or aim, a zero direction, a directional light with a position or an
                aim, a cone drawn about an aimed direction, a range outside its domain, an out-of-range paint draw, or a
                sky whose radius, segment count or image cannot be drawn.
        """
        if self.lighting.mode not in LIGHT_RESAMPLE_MODES:
            raise ValueError(
                f"lighting.mode must be one of {list(LIGHT_RESAMPLE_MODES)}, got {self.lighting.mode!r}"
            )
        _unit(self.lighting.aim_point, "lighting.aim_point")
        for name, light in self.lighting.lights.items():
            where = f"lighting.lights.{name}"
            if light.kind not in LIGHT_KINDS:
                raise ValueError(f"{where}.kind must be one of {list(LIGHT_KINDS)}, got {light.kind!r}")
            _unit(light.direction, f"{where}.direction")
            draw = light.draw
            if not 0.0 <= float(draw.chance) <= 1.0:
                raise ValueError(f"{where}.draw.chance is a probability [-], got {draw.chance!r}")
            if not 0.0 <= float(draw.direction_deg) < _MAX_DIRECTION_DEG:
                raise ValueError(
                    f"{where}.draw.direction_deg is a half-angle [deg] in [0, {_MAX_DIRECTION_DEG}), got "
                    f"{draw.direction_deg!r}"
                )
            if any(float(value) < 0.0 for value in draw.position):
                raise ValueError(f"{where}.draw.position is a half-range per axis [m], got {draw.position!r}")
            if draw.aim not in _AIM_MODES:
                raise ValueError(f"{where}.draw.aim must be one of {list(_AIM_MODES)}, got {draw.aim!r}")
            if draw.aim == "centre" and float(draw.direction_deg) > 0.0:
                raise ValueError(
                    f"{where} states both draw.aim='centre' and a draw.direction_deg of {draw.direction_deg}: aiming "
                    f"replaces the direction the cone is drawn in, so the two are one answer too many"
                )
            if light.kind == "directional":
                # A directional light's rays are parallel: it has no position to read and none to aim from. Written
                # through, either setting would sit in the config and change nothing a frame shows.
                if any(float(value) != 0.0 for value in light.position) or any(
                    float(value) != 0.0 for value in draw.position
                ):
                    raise ValueError(
                        f"{where} is a directional light with a position ({light.position} with draw.position "
                        f"{draw.position}): its rays are parallel, so the tracer reads its direction alone and the "
                        f"position would never land. State kind='spot' for a light that is somewhere"
                    )
                if draw.aim != "held":
                    raise ValueError(
                        f"{where}.draw.aim is {draw.aim!r} on a directional light, which has no position to aim from; "
                        f"aiming is a spot's"
                    )
            elif draw.aim == "centre":
                moved = any(float(value) > 0.0 for value in draw.position)
                at_aim = tuple(float(v) for v in light.position) == tuple(float(v) for v in self.lighting.aim_point)
                if not moved and at_aim:
                    raise ValueError(
                        f"{where} is a spot standing exactly on lighting.aim_point with no position draw, so the "
                        f"direction it would be aimed in is the zero vector; move it or drop the aim"
                    )
        for body, entry in self.paint.items():
            if not str(body).strip():
                raise ValueError("appearance.paint has an empty body expression; it matches every shape")
            if not 0.0 <= float(entry.hue_deg) < 360.0:
                raise ValueError(f"paint.{body}.hue_deg is an angle [deg] in [0, 360), got {entry.hue_deg!r}")
            for field in ("saturation", "value"):
                value = float(getattr(entry, field))
                if not 0.0 <= value < 1.0:
                    raise ValueError(
                        f"paint.{body}.{field} is a multiplicative half-range [-] in [0, 1), got {value!r}"
                    )
        for body, entry in self.texture.items():
            where = f"texture.{body}"
            if not str(body).strip():
                raise ValueError("appearance.texture has an empty body expression; it matches every shape")
            if entry.pattern not in MAP_PATTERNS:
                raise ValueError(f"{where}.pattern must be one of {list(MAP_PATTERNS)}, got {entry.pattern!r}")
            if not 0.0 <= float(entry.chance) <= 1.0:
                raise ValueError(f"{where}.chance is a probability [-], got {entry.chance!r}")
            if entry.pattern == "asset" and float(entry.chance) < 1.0:
                raise ValueError(
                    f"{where}.chance is {entry.chance} with pattern='asset': the draw would choose between the body's "
                    f"own map and the body's own map, which is a setting that never lands. State a generated pattern"
                )
            for factor in entry.repeat:
                if float(factor) <= 0.0:
                    raise ValueError(f"{where}.repeat is a tiling factor per axis [-], got {entry.repeat!r}")
            jitter = float(entry.repeat_jitter)
            if not 0.0 <= jitter < 1.0:
                raise ValueError(f"{where}.repeat_jitter is a multiplicative half-range [-] in [0, 1), got {jitter!r}")
            if int(entry.size) < 2:
                raise ValueError(f"{where}.size is an edge in px, at least 2, got {entry.size!r}")
            if int(entry.squares) < 1:
                raise ValueError(f"{where}.squares counts squares across, at least 1, got {entry.squares!r}")
        if self.sky is not None:
            if not float(self.sky.radius) > 0.0:
                raise ValueError(f"sky.radius is a distance [m], got {self.sky.radius!r}")
            if int(self.sky.segments) < _MIN_SKY_SEGMENTS:
                raise ValueError(
                    f"sky.segments is a count of latitude bands, at least {_MIN_SKY_SEGMENTS} so an equirectangular "
                    f"map does not read as facets, got {self.sky.segments!r}"
                )
            if self.sky.image is not None and not Path(str(self.sky.image)).is_file():
                # The renderer loads the map when it builds its texture table, and a path it cannot read fails there
                # with "Failed to load texture" and a context that is half built. This is the same mistake, said while
                # the statement is being made.
                raise ValueError(
                    f"sky.image is {self.sky.image!r}, which is not a file this machine can read; state a path to an "
                    f"equirectangular image, or no image at all for a flat sky"
                )


def _unit(vector: Sequence[float], where: str) -> tuple[float, float, float]:
    """Returns `vector` normalised, refusing the zero vector.

    Raises:
        ValueError: If the vector has no length — a light pointing nowhere, which the tracer would shade as a NaN.
    """
    values = [float(value) for value in vector]
    if len(values) != 3:
        raise ValueError(f"{where} is a direction of three components [-], got {tuple(vector)!r}")
    length = math.sqrt(sum(value * value for value in values))
    if length == 0.0:
        raise ValueError(f"{where} is the zero vector, which is not a direction a light can point in")
    return (values[0] / length, values[1] / length, values[2] / length)
