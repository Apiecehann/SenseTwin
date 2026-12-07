"""The appearance *draws*: what one episode samples out of a stated :class:`~tasks.appearance_cfg.AppearanceCfg`.

:func:`draws_lighting` says when a rig is re-drawn, the two ``sample_*`` functions say what is written, the two
``*_targets`` functions resolve a body expression to the rows it paints once, and the ``_``-prefixed helpers are the
maths behind them. It is separate from the statement in :mod:`tasks.appearance_cfg` because a draw consumes
randomness per episode and a statement does not; ``tasks/appearance.py`` re-exports both halves.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch

from sensetwin.sim.backends import linear_to_srgb, srgb_to_linear
from sensetwin.sensors.vision.appearance import LightState, MapState, PaintState, ShapeRow, map_image
from sensetwin.envs.appearance_cfg import _unit

_MIN_REPEAT: float = 1.0e-3
"""The smallest tiling factor a draw may produce [-]. At zero a map is sampled at one texel, which is a flat colour."""


def draws_lighting(cfg: LightingCfg, *, worlds: Sequence[int], drawn: bool) -> bool:
    """Whether a reset of `worlds` is a moment this rig is re-drawn at.

    Args:
        cfg: The rig's config.
        worlds: The environments this reset covers [-].
        drawn: Whether a rig has already been written in this run.

    Returns:
        ``True`` for ``"run"`` until the first draw, and for ``"wave"`` when environment 0 — the wave's leader — is in
        the reset. A reset that covers no environment draws nothing.
    """
    if not cfg.enabled or not worlds:
        return False
    if cfg.mode == "run":
        return not drawn
    return 0 in worlds


def sample_lighting(
    cfg: LightingCfg,
    *,
    worlds: Sequence[int],
    generator: torch.Generator | None = None,
) -> tuple[LightState, ...]:
    """Draws one rig: every light of the config, with what this episode's draw says about it.

    A light's **on/off** is drawn once and is the same in every environment, because the tracer's light array is
    scene-wide: two environments of one wave cannot be lit by different numbers of the same light. A spot's **position**
    and **direction** are drawn per environment, because a spot is written per environment and its position is stated in
    an environment's frame.

    Args:
        cfg: The rig's config, verified by :meth:`AppearanceCfg.verify` when the config was built.
        worlds: The environments a spot is drawn for, i.e. every environment the scene has [-].
        generator: Optional torch RNG, ``None`` for the global one.

    Returns:
        The lights, in config order: one entry per directional light and one per environment per spot. This is the whole
        tracer array, so a caller writes it whole.
    """
    rig: list[LightState] = []
    for name, light in cfg.lights.items():
        on = bool(float(torch.rand((), generator=generator)) < float(light.draw.chance))
        stated = _unit(light.direction, f"lighting.lights.{name}.direction")
        if light.kind != "spot":
            rig.append(
                LightState(
                    name=name,
                    kind=light.kind,
                    active=on,
                    position=(0.0, 0.0, 0.0),
                    direction=_draw_cone(stated, float(light.draw.direction_deg), generator),
                    world=None,
                )
            )
            continue
        for world in worlds:
            position = _draw_position(light, generator)
            if light.draw.aim == "centre":
                direction = _unit(
                    [float(cfg.aim_point[axis]) - position[axis] for axis in range(3)],
                    f"lighting.lights.{name} aimed at lighting.aim_point",
                )
            else:
                direction = _draw_cone(stated, float(light.draw.direction_deg), generator)
            rig.append(
                LightState(
                    name=name,
                    kind="spot",
                    active=on,
                    position=position,
                    direction=direction,
                    world=int(world),
                )
            )
    return tuple(rig)


def paint_targets(cfg: AppearanceCfg, rows: Sequence[ShapeRow]) -> dict[str, tuple[ShapeRow, ...]]:
    """Returns the shape rows each paint entry matches, refusing an entry that matches none.

    Resolved **once**, at environment construction, because that is the only moment the refusal can be early: the scene's
    rows exist and no episode has been drawn yet. A paint entry that matches nothing is a setting that would never land
    — a body expression for an object this task does not build — and it is refused here rather than silently drawing
    nothing for the rest of a run.

    Args:
        cfg: The appearance config.
        rows: The built model's shape rows, from :func:`sensetwin.sensors.appearance.shape_rows`.

    Returns:
        Body expression to the rows it paints, with an empty tuple for an entry whose ranges are all zero.

    Raises:
        ValueError: If an entry's expression matches no shape of the built scene.
    """
    found: dict[str, tuple[ShapeRow, ...]] = {}
    missing: list[str] = []
    for body in cfg.paint:
        lowered = str(body).lower()
        matched = tuple(row for row in rows if lowered in row.label.lower())
        found[str(body)] = matched
        if not matched:
            missing.append(str(body))
    if missing:
        # The same shape of refusal the contact callbacks make (``deps.newton_contact._select_shapes``): name what did
        # not match, and name what did, because the useful question is which body expression the scene *does* carry.
        raise ValueError(
            f"appearance.paint names {missing}, which match no shape of the built scene; the entries that do match are "
            f"{ {body: len(rows_) for body, rows_ in found.items() if rows_} } (the scene has {len(rows)} shapes)"
        )
    return found


def sample_paint(
    cfg: AppearanceCfg,
    targets: Mapping[str, Sequence[ShapeRow]],
    *,
    worlds: Sequence[int],
    generator: torch.Generator | None = None,
) -> tuple[PaintState, ...]:
    """Draws this episode's paint for the environments being reset.

    The draw is about the colour each shape was **built** with — the row as :func:`paint_targets` read it — and not
    about the row it holds now, so a body painted every episode is drawn afresh from its authored colour rather than
    compounding. That is why the rows are resolved once and handed in, rather than re-read per episode.

    Args:
        cfg: The appearance config.
        targets: Body expression to the rows it paints, from :func:`paint_targets`.
        worlds: The environments this reset covers; a row in another environment keeps the paint it has [-].
        generator: Optional torch RNG, ``None`` for the global one.

    Returns:
        The rows to write: one per (body, environment) with a non-zero draw, and nothing for an entry that is held.
    """
    painted: list[PaintState] = []
    for body, rows in targets.items():
        entry = cfg.paint.get(body)
        if entry is None or entry.held():
            continue
        wanted = {int(world) for world in worlds}
        for row in rows:
            if row.world not in wanted:
                continue
            painted.append(PaintState(index=row.index, colour=_jitter(row.colour, entry, generator)))
    return tuple(painted)


def texture_targets(
    cfg: AppearanceCfg,
    rows: Sequence[ShapeRow],
    *,
    samplable: Sequence[ShapeRow],
) -> dict[str, tuple[ShapeRow, ...]]:
    """Returns the shape rows each texture entry matches, refusing an entry that matches none, or none that can be mapped.

    Resolved once, at environment construction, for the reason :func:`paint_targets` is: the scene's rows exist and no
    episode has been drawn yet, so a body expression for an object this task does not build is refused here rather than
    drawing nothing for the rest of a run.

    The second refusal is this draw's own. A map lands on a **mesh with per-vertex UVs** and nowhere else — a primitive
    is not a shape the tracer samples a texture on at all — so an entry that matches only flat bodies is refused with the
    shapes it matched, because the useful sentence is "this body cannot wear a map", not a frame that quietly looks the
    same.

    Args:
        cfg: The appearance config.
        rows: Every shape of the built model, from :func:`sensetwin.sensors.appearance.shape_rows`.
        samplable: The subset that carries a UV set, from :func:`sensetwin.sensors.appearance.map_rows`.

    Returns:
        Body expression to the rows it maps.

    Raises:
        ValueError: If an entry's expression matches no shape of the built scene, or matches shapes that cannot be
            mapped. An entry whose draw is held is returned with no rows and refuses nothing, because it asks for nothing.
    """
    mappable = {row.index for row in samplable}
    found: dict[str, tuple[ShapeRow, ...]] = {}
    missing: list[str] = []
    flat: list[str] = []
    for body, entry in cfg.texture.items():
        lowered = str(body).lower()
        matched = tuple(row for row in rows if lowered in row.label.lower())
        if entry.held():
            # A held entry asks for the map the body's own asset already binds, so it is a *declaration* a family may
            # carry for an object its scene does or does not hold — the key a config file sets — and a scene without the
            # object has nothing to refuse. This is checked **before** the match, because the other order refused the
            # task's own held key the moment a config stated any other appearance (`docs/envs/appearance.md`).
            found[str(body)] = ()
            continue
        if not matched:
            missing.append(str(body))
            continue
        carriers = tuple(row for row in matched if row.index in mappable)
        if not carriers:
            flat.append(f"{body} ({len(matched)} flat shape(s), e.g. {matched[0].label})")
            continue
        found[str(body)] = carriers
    if missing:
        raise ValueError(
            f"appearance.texture names {missing}, which match no shape of the built scene; the entries that do match "
            f"are { {body: len(rows_) for body, rows_ in found.items() if rows_} } (the scene has {len(rows)} shapes)"
        )
    if flat:
        raise ValueError(
            f"appearance.texture names {flat}, which carry no UV set, so a map has nowhere to land on them; the shapes "
            f"of this scene that can wear a map are {[row.label for row in samplable]}"
        )
    return found


def sample_texture(
    cfg: AppearanceCfg,
    targets: Mapping[str, Sequence[ShapeRow]],
    *,
    worlds: Sequence[int],
    generator: torch.Generator | None = None,
) -> tuple[MapState, ...]:
    """Draws this episode's maps for the environments being reset.

    The map is per environment, like the paint and unlike the rig, because ``shape_texture_ids`` is a row per shape and a
    shape belongs to one environment. An environment not covered keeps the map it has.

    Args:
        cfg: The appearance config.
        targets: Body expression to the rows it maps, from :func:`texture_targets`.
        worlds: The environments this reset covers [-].
        generator: Optional torch RNG, ``None`` for the global one.

    Returns:
        The rows to write: one per (body, environment) that wears a drawn map, and nothing for an entry that is held or
        whose :attr:`TextureCfg.chance` says this episode keeps the asset's own.
    """
    drawn: list[MapState] = []
    wanted = {int(world) for world in worlds}
    for body, rows in targets.items():
        entry = cfg.texture.get(body)
        if entry is None or entry.held():
            continue
        image = None
        for row in rows:
            if row.world not in wanted:
                continue
            if float(entry.chance) < 1.0 and float(torch.rand(1, generator=generator)) >= float(entry.chance):
                continue
            if image is None and entry.pattern != "asset":
                # One image per (body, episode), not per row: the environments of a wave wear the same pattern.
                image = map_image(entry.pattern, size=int(entry.size), squares=int(entry.squares))
            drawn.append(MapState(index=row.index, image=image, repeat=_draw_repeat(entry, generator)))
    return tuple(drawn)


def _draw_repeat(entry: "TextureCfg", generator: torch.Generator | None) -> tuple[float, float]:
    """Returns one map's UV tiling for this draw: the stated tiling, jittered multiplicatively per axis [-].

    Each axis is drawn separately, so a jitter of ``0.25`` stretches u and v by different factors — the same statement
    :attr:`PaintCfg.value` makes about a colour, one subject over. The factor is floored at :data:`_MIN_REPEAT`, because
    a zero tiling samples a single texel and would be a flat colour rather than a map.
    """
    jitter = float(entry.repeat_jitter)
    factors = []
    for stated in entry.repeat:
        factor = float(stated)
        if jitter > 0.0:
            low, high = 1.0 - jitter, 1.0 + jitter
            factor *= float(torch.empty(()).uniform_(low, high, generator=generator))
        factors.append(max(factor, _MIN_REPEAT))
    return (factors[0], factors[1])


def _jitter(colour: Sequence[float], entry: "PaintCfg", generator: torch.Generator | None) -> tuple[float, float, float]:
    """Returns one authored row, drawn about: hue offset, saturation and value factors, in the linear space."""
    hue = float(torch.empty(()).uniform_(-float(entry.hue_deg), float(entry.hue_deg), generator=generator))
    low = 1.0 - float(entry.saturation)
    high = 1.0 + float(entry.saturation)
    saturation = float(torch.empty(()).uniform_(low, high, generator=generator))
    low, high = 1.0 - float(entry.value), 1.0 + float(entry.value)
    value = float(torch.empty(()).uniform_(low, high, generator=generator))
    linear = tuple(_clamp(srgb_to_linear(float(channel))) for channel in colour)
    h, s, v = _rgb_to_hsv(linear)
    drawn = _hsv_to_rgb((h + hue / 360.0) % 1.0, _clamp(s * saturation), _clamp(v * value))
    return tuple(_clamp(linear_to_srgb(channel)) for channel in drawn)


def _draw_position(light: "LightCfg", generator: torch.Generator | None) -> tuple[float, float, float]:
    """Returns the light's position for this draw: uniform per axis about the stated one [m]."""
    half = [float(value) for value in light.draw.position]
    drawn = []
    for axis in range(3):
        low = float(light.position[axis]) - half[axis]
        drawn.append(float(torch.empty(()).uniform_(low, low + 2.0 * half[axis], generator=generator)))
    return (drawn[0], drawn[1], drawn[2])


def _draw_cone(
    direction: Sequence[float], half_angle_deg: float, generator: torch.Generator | None
) -> tuple[float, float, float]:
    """Returns a direction drawn inside a cone about `direction`, uniform over the cone's solid angle [-].

    Uniform in solid angle rather than in angle: a fixed angular step puts more directions per steradian at the rim, so
    an "up to 25 degrees" draw that stepped linearly would spend most of its samples near 25 degrees and read as a wider
    tilt than it is.
    """
    axis = _unit(direction, "a light's direction")
    if half_angle_deg <= 0.0:
        return axis
    cosine = math.cos(math.radians(float(half_angle_deg)))
    u = float(torch.rand((), generator=generator))
    phi = 2.0 * math.pi * float(torch.rand((), generator=generator))
    cos_theta = 1.0 - u * (1.0 - cosine)
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    # Two unit vectors completing the axis, so the tilt can be put anywhere around it.
    helper = (0.0, 0.0, 1.0) if abs(axis[2]) < 0.9 else (1.0, 0.0, 0.0)
    side = _unit(
        [axis[1] * helper[2] - axis[2] * helper[1], axis[2] * helper[0] - axis[0] * helper[2],
         axis[0] * helper[1] - axis[1] * helper[0]],
        "a light's direction",
    )
    other = (
        axis[1] * side[2] - axis[2] * side[1],
        axis[2] * side[0] - axis[0] * side[2],
        axis[0] * side[1] - axis[1] * side[0],
    )
    return _unit(
        [
            axis[i] * cos_theta + (side[i] * math.cos(phi) + other[i] * math.sin(phi)) * sin_theta
            for i in range(3)
        ],
        "a drawn light direction",
    )


def _clamp(value: float) -> float:
    """Returns `value` inside ``[0, 1]``, the range a colour channel has."""
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def _rgb_to_hsv(colour: Sequence[float]) -> tuple[float, float, float]:
    """Returns the HSV of a linear RGB triple [-]: hue a fraction of a turn, saturation and value in ``[0, 1]``."""
    red, green, blue = (float(channel) for channel in colour)
    high, low = max(red, green, blue), min(red, green, blue)
    span = high - low
    if span == 0.0:
        return 0.0, 0.0, high
    if high == red:
        hue = ((green - blue) / span) % 6.0
    elif high == green:
        hue = (blue - red) / span + 2.0
    else:
        hue = (red - green) / span + 4.0
    return hue / 6.0, (0.0 if high == 0.0 else span / high), high


def _hsv_to_rgb(hue: float, saturation: float, value: float) -> tuple[float, float, float]:
    """Returns the linear RGB triple of an HSV colour, the inverse of :func:`_rgb_to_hsv`."""
    sector = (hue % 1.0) * 6.0
    index = int(sector) % 6
    fraction = sector - int(sector)
    low = value * (1.0 - saturation)
    falling = value * (1.0 - saturation * fraction)
    rising = value * (1.0 - saturation * (1.0 - fraction))
    return (
        (value, rising, low),
        (falling, value, low),
        (low, value, rising),
        (low, falling, value),
        (rising, low, value),
        (value, low, falling),
    )[index]
