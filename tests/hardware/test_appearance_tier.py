"""The sky ball's level: the number that makes an environment map draw as itself.

The tracer has no unlit material — every surface is ``albedo * (ambient + sum(lights))`` — and the ball's normals are
pinned to up so that factor is **one number per channel** for a rig of directional lights. This is the arithmetic that
produces the reciprocal of that number, and it is arithmetic about a *kernel's* constants: ``sky``, ``ground`` and
``ambient_intensity`` are literals in ``warp_raytrace.render`` with no configuration seam behind them, so the only
thing that can catch a wrong copy of them is a measurement. ``tests/integration/test_sky_render.py`` is the measurement
(with a white map the frame reads 255); these tests are the formula, against a stub context, so a change to it is caught
without a scene.

The stub holds the light arrays the way the real context does — ``lights_active``, ``lights_type``,
``lights_orientation`` — because that is what :func:`hardware.sensors.appearance.read_light_rig` reads back: the level
is deliberately a function of **the light the tracer actually holds** and not of a rig a caller meant to write.
"""

from __future__ import annotations

import numpy as np
import pytest

from hardware.sensors.appearance import ShapeRow, sky_level, write_sky

DIRECTIONAL = 1
"""The tracer's own ``RenderLightType.DIRECTIONAL`` [-]. ``lighting.compute_lighting`` branches on exactly this."""

SPOT = 0
"""The tracer's own ``RenderLightType.SPOTLIGHT`` [-]; see :data:`DIRECTIONAL`."""

RENDERER_LIGHT = (-0.5773502691896257, 0.5773502691896257, -0.5773502691896257)
"""The direction of the light ``create_default_light`` writes [--], which is what a scene with no rig is lit by."""


class _Array:
    """A stand-in for a ``warp.array``: the read-back calls ``.numpy()`` and nothing else."""

    def __init__(self, values):
        self._values = np.asarray(values)

    def numpy(self):
        return self._values


class _Config:
    """The slice of the render config the level depends on: whether the ambient term exists at all."""

    def __init__(self, ambient: bool = True):
        self.enable_ambient_lighting = ambient


class _Context:
    """A render context's light arrays, as the read-back sees them."""

    def __init__(self, *, active=None, kinds=None, orientations=None):
        self.lights_active = None if active is None else _Array(active)
        self.lights_type = None if kinds is None else _Array(kinds)
        self.lights_orientation = None if orientations is None else _Array(orientations)
        self.lights_position = None if active is None else _Array([[0.0, 0.0, 0.0]] * len(active))


class _Appearance:
    """The slice of :class:`~hardware.sensors.appearance.TracerAppearance` the level reads.

    The config belongs to the appearance and not to the context, which is the shape the declared Newton left: the
    settings moved off the render context and onto the sensor that builds it.
    """

    def __init__(self, context: _Context, config: _Config):
        self.context = context
        self.config = config
        self.kind_codes = {"spot": SPOT, "directional": DIRECTIONAL}


def _level(*, ambient: bool = True, active=(), kinds=(), orientations=()):
    """Returns the level for a stub context holding the given light arrays."""
    return sky_level(
        _Appearance(
            _Context(
                active=list(active),
                kinds=[DIRECTIONAL if kind is None else kind for kind in kinds],
                orientations=[RENDERER_LIGHT if value is None else value for value in orientations],
            ),
            _Config(ambient),
        )
    )


def test_with_no_light_the_level_is_the_ambient_term_alone():
    """Ambient lighting is on in this stack, so a scene whose arrays are empty is still shaded -- by the sky colour."""
    assert _level() == pytest.approx((1.0 / 0.2, 1.0 / 0.2, 1.0 / 0.225))


def test_a_directional_light_adds_its_own_cosine():
    """``compute_lighting`` returns ``max(0, dot(normal, -orientation))`` for a directional light; the normal is up."""
    down = (0.0, 0.0, -1.0)
    assert _level(active=[True], kinds=[DIRECTIONAL], orientations=[down]) == pytest.approx(
        (1.0 / 1.2, 1.0 / 1.2, 1.0 / 1.225)
    )
    up = (0.0, 0.0, 1.0)
    assert _level(active=[True], kinds=[DIRECTIONAL], orientations=[up]) == pytest.approx(_level())


def test_the_renderers_own_light_gives_the_measured_level():
    """The number the docs quote, pinned to the formula that produces it.

    ``create_default_light`` points the scene's one light from ``(-1, 1, -1)``, whose cosine against up is
    ``1 / sqrt(3)``; the level is what cancels the ambient plus that.
    """
    level = _level(active=[True], kinds=[DIRECTIONAL], orientations=[RENDERER_LIGHT])
    assert level == pytest.approx((1.2864, 1.2864, 1.2463), abs=5e-5)


def test_an_inactive_light_contributes_nothing():
    """A light that is off is a light the tracer does not shade with, so the level must not count it."""
    off = _level(active=[False], kinds=[DIRECTIONAL], orientations=[(0.0, 0.0, -1.0)])
    assert off == pytest.approx(_level())


def test_a_spot_is_left_out():
    """A spot's contribution varies across a ball tens of metres wide, where its falloff is under 2 %.

    So it is deliberately not in the level: counting it would be a number that is wrong everywhere instead of one that is
    right almost everywhere.
    """
    with_spot = _level(active=[True], kinds=[SPOT], orientations=[(0.0, 0.0, -1.0)])
    assert with_spot == pytest.approx(_level())


def test_a_flat_direction_is_not_a_light():
    """A zero direction is refused where a rig is stated, and a read-back of arrays that hold one divides by nothing."""
    assert _level(active=[True], kinds=[DIRECTIONAL], orientations=[(0.0, 0.0, 0.0)]) == pytest.approx(_level())


def test_no_ambient_and_no_light_has_no_finite_level():
    """Every frame would be black there, and a division by zero would be a colour no frame can hold."""
    assert _level(ambient=False) == (0.0, 0.0, 0.0)


# --------------------------------------------------------------------------- the write


class _Colours:
    """A stand-in for ``model.shape_color``: ``numpy()`` out, ``assign()`` back, as the writer uses it."""

    def __init__(self, rows):
        self._rows = np.asarray(rows, dtype=np.float32)

    def numpy(self):
        return self._rows.copy()

    def assign(self, values):
        self._rows = np.asarray(values, dtype=np.float32)


class _Model:
    def __init__(self, rows):
        self.shape_color = _Colours(rows)


def test_the_write_lands_the_level_on_the_balls_own_rows():
    """The rows the ball owns take the level; every other row of the colour array is left exactly as it was."""
    appearance = _Appearance(
        _Context(active=[True], kinds=[DIRECTIONAL], orientations=[RENDERER_LIGHT]), _Config()
    )
    appearance.model = _Model([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [0.25, 0.25, 0.25]])
    rows = (ShapeRow(index=1, world=-1, label="Sky", colour=(1.0, 1.0, 1.0)),)
    write_sky(appearance, rows)
    written = appearance.model.shape_color.numpy()
    assert written[1] == pytest.approx((1.2864, 1.2864, 1.2463), abs=5e-5)
    assert written[0] == pytest.approx((0.5, 0.5, 0.5))
    assert written[2] == pytest.approx((0.25, 0.25, 0.25))


def test_the_write_does_nothing_with_no_rows():
    """A scene with no sky has nothing to level, and the write must not touch the array to say so."""
    appearance = _Appearance(_Context(), _Config())
    appearance.model = _Model([[0.5, 0.5, 0.5]])
    before = appearance.model.shape_color.numpy().copy()
    write_sky(appearance, ())
    assert appearance.model.shape_color.numpy() == pytest.approx(before)
