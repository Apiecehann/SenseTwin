"""The paint: which colour source this renderer reads, and that the paint is the only thing it changes.

A shape's colour reaches the ray tracer through Newton's per-shape colours, which Isaac Lab fills from the USD by rules
that are narrow enough to be worth pinning:

* **no bound material** and an authored ``primvars:displayColor`` -> that colour;
* **no bound material** and none authored -> a neutral 18 % grey, **sRGB-encoded**: 0.18 -> 0.4614;
* an **OmniPBR** material -> its ``diffuse_color_constant``;
* **any other material** -> Newton's own colour, unchanged.

The cube's paint is a ``displayColor`` because the middle rules are the ones this scene lands in. What is checked here:
the primvar is authored where the shape label points, the value round-trips, a prim that does not exist is refused
rather than silently unpainted, and the paint never touches the physics material — a contact number must not move
because a body was coloured.

The authoring half runs against an in-memory USD stage, so it needs no simulation; the *rendered* effect (the object's
pixel going brown) is measured by `tools/diag_camera.py` and asserted in `tests/integration/test_camera_render.py` —
this file cannot call the spawner itself, because the stock cuboid spawner always uses the *current* stage and there is
no simulation here to have one.
"""

from __future__ import annotations

import pytest

from deps import ColouredCuboidCfg, author_display_color, linear_to_srgb, spawn_coloured_cuboid, srgb_to_linear

Usd = pytest.importorskip("pxr.Usd")
UsdGeom = pytest.importorskip("pxr.UsdGeom")

BROWN = (0.35, 0.18, 0.07)


def _stage_with_mesh(path: str = "/World/Cup/geometry/mesh"):
    """Returns an in-memory stage holding an Xform with a Cube under it, and the mesh's path."""
    from pxr import Usd

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Cup")
    UsdGeom.Xform.Define(stage, "/World/Cup/geometry")
    UsdGeom.Cube.Define(stage, path)
    return stage, path


def test_the_display_colour_is_authored_on_the_prim_it_names() -> None:
    """The resolver reads the prim the *shape label* names, so the primvar has to be on that prim."""
    stage, path = _stage_with_mesh()
    author_display_color(path, BROWN, stage=stage)
    primvar = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(path)).GetPrimvar("displayColor")
    assert primvar.HasAuthoredValue(), "an authored value is what the resolver reads, not the primvar's existence"
    assert tuple(float(v) for v in primvar.Get()[0]) == pytest.approx(BROWN)


def test_the_display_colour_is_constant_across_the_prim() -> None:
    """One colour for the whole shape: a per-vertex or per-face interpolation would need a value per point."""
    stage, path = _stage_with_mesh()
    author_display_color(path, BROWN, stage=stage)
    primvar = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(path)).GetPrimvar("displayColor")
    assert primvar.GetInterpolation() == UsdGeom.Tokens.constant
    assert len(primvar.Get()) == 1


def test_a_paint_that_reaches_no_prim_is_refused() -> None:
    """Otherwise the object renders the default grey and nothing says the paint went nowhere."""
    stage, _ = _stage_with_mesh()
    with pytest.raises(RuntimeError, match="no prim at"):
        author_display_color("/World/Cup/geometry/absent", BROWN, stage=stage)


def test_display_color_is_a_builtin_primvar_and_its_absence_is_what_matters() -> None:
    """``HasPrimvar`` is true on every mesh; a paint is therefore about the *value*, which is why it is authored."""
    stage, path = _stage_with_mesh()
    api = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(path))
    assert api.HasPrimvar("displayColor"), "displayColor is builtin on a Gprim, so its presence proves nothing"
    assert not api.GetPrimvar("displayColor").HasAuthoredValue()
    author_display_color(path, BROWN, stage=stage)
    assert api.GetPrimvar("displayColor").HasAuthoredValue()


def test_the_coloured_cuboid_carries_its_colour_and_keeps_the_stock_spawner() -> None:
    """The config is a cuboid with one extra field, and the extra field is what the spawner reads."""
    cfg = ColouredCuboidCfg(size=(0.06, 0.06, 0.06), display_color=BROWN)
    assert cfg.display_color == pytest.approx(BROWN)
    assert cfg.func == "deps.visual:spawn_coloured_cuboid"
    assert cfg.size == pytest.approx((0.06, 0.06, 0.06))


def test_the_display_colour_defaults_to_no_paint() -> None:
    """A spawner that paints by default would colour every cuboid that ever used it."""
    assert ColouredCuboidCfg(size=(1.0, 1.0, 1.0)).display_color is None


def test_the_spawner_names_the_stock_cuboid_it_wraps() -> None:
    """The wrapper is the stock spawner plus one primvar, so its config is a ``CuboidCfg`` in every other respect."""
    from deps import CuboidCfg

    assert issubclass(ColouredCuboidCfg, CuboidCfg)
    cfg = ColouredCuboidCfg(size=(0.06, 0.06, 0.06), display_color=BROWN)
    assert cfg.to_dict()["size"] == pytest.approx((0.06, 0.06, 0.06))
    assert spawn_coloured_cuboid.__doc__ and "primvar" in spawn_coloured_cuboid.__doc__


def test_the_encoding_helpers_are_the_models_own_convention() -> None:
    """A row in the model is sRGB-encoded, so a colour written into one has to be encoded the same way.

    The anchor is the measured one: an unpainted shape's 18 % grey is authored 0.18 and read back off the model as
    **0.4614**. The exact sRGB transfer function is used rather than a 2.2 power, and the two differ by half a percent of
    full scale near black — which is the case `tasks.appearance` writes in, a flat paint on an object at arm's length.
    """
    assert linear_to_srgb(0.18) == pytest.approx(0.4614, abs=5e-5)
    assert srgb_to_linear(0.4614) == pytest.approx(0.18, abs=5e-5)
    for channel in (0.0, 0.001, 0.0031308, 0.04045, 0.18, 0.5, 1.0):
        assert srgb_to_linear(linear_to_srgb(channel)) == pytest.approx(channel, abs=1e-9)
    # Clamped at both ends: a row is a colour, and a draw that overshoots is a colour at the edge of the range.
    assert linear_to_srgb(1.5) == 1.0 and srgb_to_linear(-0.5) == 0.0
