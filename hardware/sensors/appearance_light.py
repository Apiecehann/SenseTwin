"""The light rig and the sky: the tracer's five light arrays, written and read back.

:func:`write_light_rig` and :func:`read_light_rig` are the two statements of a rig, and :func:`sky_level` with
:func:`write_sky` is the level that cancels the shading the tracer applies to the sky ball. It is separate
from the maps because a rig is scene-wide where a map is a row per shape.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from hardware.sensors.appearance_rows import write_paint
from hardware.sensors.appearance_state import (
    _AMBIENT_INTENSITY,
    _AMBIENT_SKY,
    LightState,
    PaintState,
    ShapeRow,
    TracerAppearance,
)


def write_light_rig(
    appearance: TracerAppearance,
    rig: Sequence[LightState],
    *,
    origins: Sequence[Sequence[float]],
) -> None:
    """Writes a whole light rig into the tracer's five arrays, replacing whatever was there.

    All five arrays are written together and with the rig's length, because the shading kernel reads
    ``light_count = len(lights_active)`` and indexes the other four by it: a shorter array is an out-of-range read, and
    a longer one is a light nobody stated. The rig's length is therefore the *configuration's* (one entry per
    directional light, one per environment per spot), which is why a caller writes the whole rig rather than one light.

    ``lights_cast_shadow`` is written ``True`` for every light and no light casts a shadow: the render config's
    ``enable_shadows`` is ``False`` in this stack, and the shading pass reads the per-light flag only inside a static
    branch on it. It is written rather than omitted because the array has to exist with the rig's length; a per-light
    shadow setting would be a setting that never lands, so no config states one.

    Args:
        appearance: The live tracer state.
        rig: The lights, in the order the arrays take them. A spot's ``world`` selects the origin its position is
            translated by; a directional light is one entry for the scene and is written where it is stated.
        origins: One world position per environment [m], indexed by ``LightState.world`` — the scene's own
            ``env_origins``, so a position stated in an environment's frame lands over that environment.
    """
    import warp as wp

    device = appearance.device
    active, kinds, shadows, positions, orientations = [], [], [], [], []
    for light in rig:
        if light.kind not in appearance.kind_codes:
            raise ValueError(
                f"light {light.name!r} is a {light.kind!r}, which is not one of {sorted(appearance.kind_codes)}; "
                f"the tracer shades those and nothing else"
            )
        if light.world is None:
            origin = (0.0, 0.0, 0.0)
        elif 0 <= light.world < len(origins):
            origin = tuple(float(value) for value in origins[light.world])
        else:
            raise ValueError(
                f"light {light.name!r} is written for environment {light.world} and the scene has {len(origins)}; a "
                f"light in a frame that does not exist cannot be placed"
            )
        active.append(bool(light.active))
        kinds.append(int(appearance.kind_codes[light.kind]))
        shadows.append(True)
        positions.append(wp.vec3f(*[origin[axis] + float(light.position[axis]) for axis in range(3)]))
        orientations.append(wp.vec3f(*[float(value) for value in light.direction]))

    context = appearance.context
    context.lights_active = wp.array(active, dtype=wp.bool, device=device)
    context.lights_type = wp.array(kinds, dtype=wp.int32, device=device)
    context.lights_cast_shadow = wp.array(shadows, dtype=wp.bool, device=device)
    context.lights_position = wp.array(positions, dtype=wp.vec3f, device=device)
    context.lights_orientation = wp.array(orientations, dtype=wp.vec3f, device=device)


def read_light_rig(appearance: TracerAppearance) -> tuple[LightState, ...]:
    """Returns the rig the tracer currently holds, as it holds it.

    The read-back a test or a diagnostic needs: what a run *stated* and what the tracer *shades with* are two
    statements, and this is the second one — a light whose arrays were never written is the renderer's own default, and
    a rig is only installed if this reports it.

    Args:
        appearance: The live tracer state.

    Returns:
        One :class:`LightState` per entry of the tracer's arrays, with ``world=None`` and ``name`` set to the entry's
        index: the arrays carry no names, and a rig read back is a list of lights rather than of settings.
    """
    context = appearance.context
    if context.lights_active is None:
        return ()
    codes = {code: kind for kind, code in appearance.kind_codes.items()}
    active = context.lights_active.numpy()
    kinds = context.lights_type.numpy() if context.lights_type is not None else []
    positions = context.lights_position.numpy() if context.lights_position is not None else []
    orientations = context.lights_orientation.numpy() if context.lights_orientation is not None else []
    rig = []
    for index in range(len(active)):
        rig.append(
            LightState(
                name=str(index),
                kind=codes.get(int(kinds[index]) if index < len(kinds) else -1, "?"),
                active=bool(active[index]),
                position=tuple(float(value) for value in positions[index]) if index < len(positions) else (0.0, 0.0, 0.0),
                direction=(
                    tuple(float(value) for value in orientations[index])
                    if index < len(orientations)
                    else (0.0, 0.0, 0.0)
                ),
                world=None,
            )
        )
    return tuple(rig)


def sky_level(appearance: TracerAppearance) -> tuple[float, float, float]:
    """Returns the colour the sky ball must hold for a frame to draw its map rather than a lit dome.

    The reciprocal of the shading the tracer would otherwise apply to it, read off **the light arrays the tracer
    actually holds** rather than off a rig a caller meant to write: those agree only after :func:`write_light_rig` has
    run, and a scene whose rig is never written is lit by the renderer's own light, which no configuration states.

    A ball's vertex normals are pinned to up (``deps.newton_sky``), and that is what makes this one number. The tracer's
    ambient term is ``sky * hemispheric + ground * (1 - hemispheric)`` with ``hemispheric = 0.5 * (dot(normal, up) + 1)``,
    so an up-facing normal takes the sky colour and none of the ground; each **directional** light adds
    ``max(0, dot(normal, -orientation))``. A **spot** is left out on purpose: its falloff varies across a ball tens of
    metres wide, where ``1 / (1 + 0.02 d^2)`` is under 2 %.

    Args:
        appearance: The live tracer state.

    Returns:
        The colour to write into the ball's rows [-], per channel. All three are zero when the tracer would shade the
        ball by nothing at all — ambient lighting off and no light on — where no finite colour cancels the shading.
    """
    gain = [0.0, 0.0, 0.0]
    if bool(appearance.config.enable_ambient_lighting):
        for channel in range(3):
            gain[channel] += _AMBIENT_INTENSITY * _AMBIENT_SKY[channel]
    for light in read_light_rig(appearance):
        if not light.active or light.kind != "directional":
            continue
        length = math.sqrt(sum(float(value) ** 2 for value in light.direction))
        if length == 0.0:
            continue
        # `compute_lighting` takes `L = -orientation` for a directional light and returns `max(0, dot(normal, L))`.
        ndotl = max(0.0, -float(light.direction[2]) / length)
        for channel in range(3):
            gain[channel] += ndotl
    return tuple(1.0 / value if value > 0.0 else 0.0 for value in gain)


def write_sky(appearance: TracerAppearance, rows: Sequence[ShapeRow]) -> None:
    """Writes the sky ball's colour rows to the level that cancels the shading the tracer applies to it.

    Called whenever a rig is written — the level is a function of the light the tracer holds — and at the first reset of
    a scene that has no rig. The **map** the ball wears is not written here: it is set on the mesh when the ball is added
    (:mod:`deps.newton_sky`), so the renderer loads it once with the scene, exactly as it does for any other mesh.

    Args:
        appearance: The live tracer state.
        rows: The ball's rows, from :func:`shape_rows` filtered by label; nothing is written for none.
    """
    if not rows:
        return
    write_paint(appearance, [PaintState(index=row.index, colour=sky_level(appearance)) for row in rows])
