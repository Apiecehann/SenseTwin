"""The map: the generated patterns, the tiling draw, and the surfaces a texture may land on at all.

`tests/tasks/test_appearance.py` holds the statement and the rig and `test_appearance_paint.py` the colour row; this is
the map the tracer multiplies into that row, drawn per environment on the shape rows `_map_rows` adds to `_rows`."""

from __future__ import annotations

import pytest
import torch

from hardware.sensors.appearance import MAP_PATTERNS, ShapeRow, map_image
from tasks.appearance import (
    AppearanceCfg,
    PaintCfg,
    TextureCfg,
    paint_targets,
    sample_texture,
    texture_entries,
    texture_targets,
)

from _appearance_scene import _refused, _rows


def _map_rows() -> tuple[ShapeRow, ...]:
    """Returns the three flat rows of :func:`_rows` plus one mesh with UVs per environment, the painted object."""
    return _rows() + (
        ShapeRow(index=59, world=0, label="/World/envs/env_0/Vase/geometry/body_visual", colour=(0.1333, 0.5333, 0.2)),
        ShapeRow(index=120, world=1, label="/World/envs/env_1/Vase/geometry/body_visual", colour=(0.1333, 0.5333, 0.2)),
    )


def _samplable(rows):
    """Returns the rows of ``rows`` that carry a UV set, as the render context reports them."""
    return tuple(row for row in rows if "Vase" in row.label)


def test_a_generated_map_is_a_multiplier_in_four_channels() -> None:
    """A pattern is greyscale and opaque because the tracer multiplies it into a colour row, not into a colour.

    The channels are the whole contract: the shading pass takes ``cw_mul(albedo, tex)``, so a map with a colour of its
    own would be a *second* colour statement competing with the paint, and one without an alpha channel is an image the
    tracer's sampler cannot unpack.
    """
    import numpy as np

    for pattern in MAP_PATTERNS:
        if pattern == "asset":
            continue
        image = map_image(pattern, size=16, squares=4)
        assert image.shape == (16, 16, 4) and image.dtype == np.uint8
        assert (image[:, :, 3] == 255).all(), "a map is opaque"
        assert (image[:, :, 0] == image[:, :, 1]).all() and (image[:, :, 0] == image[:, :, 2]).all(), (
            f"{pattern} is not greyscale"
        )
    assert set(np.unique(map_image("checker", size=16, squares=4)[:, :, 0])) == {0, 255}
    assert set(np.unique(map_image("stripes", size=16, squares=4)[:, :, 0])) == {0, 255}
    assert len(np.unique(map_image("gradient", size=16)[:, :, 0])) == 16, "a gradient is a ramp, not a step"


@pytest.mark.parametrize(
    ("pattern", "size", "squares", "fragment"),
    (
        ("plaid", 16, 4, "map pattern"),
        ("asset", 16, 4, "the shape's own asset binds"),
        ("checker", 1, 4, "at least 2 px"),
        ("checker", 16, 0, "at least 1 square"),
    ),
)
def test_a_map_that_could_not_be_built_is_refused(pattern, size, squares, fragment: str) -> None:
    """A map is a statement about pixels, so a pattern nobody has, or a grid of no pixels, is refused."""
    with pytest.raises(ValueError, match=fragment):
        map_image(pattern, size=size, squares=squares)


def test_a_texture_draw_puts_one_pattern_on_every_environment_it_covers() -> None:
    """The map is per environment and the pattern is per body: the rows of a wave wear the same drawn image."""
    rows = _map_rows()
    cfg = AppearanceCfg(texture={"Vase": TextureCfg(pattern="checker", squares=4)})
    cfg.verify()
    targets = texture_targets(cfg, rows, samplable=_samplable(rows))
    drawn = sample_texture(cfg, targets, worlds=[0, 1])

    assert [state.index for state in drawn] == [59, 120], "one row per (body, environment), in row order"
    assert all(state.image is not None for state in drawn), 'a generated pattern is not the asset\'s map'
    assert drawn[0].image is drawn[1].image, "one image per (body, episode), not per environment"
    assert drawn[0].repeat == (1.0, 1.0), "a held tiling is the stated one"


def test_a_texture_entry_that_asks_for_the_assets_own_map_is_held() -> None:
    """The identity statement: pattern 'asset' with no tiling draw asks for the map that is already there."""
    entry = TextureCfg(pattern="asset")
    assert entry.held()
    assert not TextureCfg(pattern="checker").held()
    assert not TextureCfg(repeat=(2.0, 2.0)).held(), "a stated tiling is a draw, even of the asset's own map"

    rows = _map_rows()
    cfg = AppearanceCfg(texture={"Vase": entry})
    targets = texture_targets(cfg, rows, samplable=_samplable(rows))
    assert targets == {"Vase": ()}, "a held entry carries no rows"
    assert sample_texture(cfg, targets, worlds=[0, 1]) == ()


def test_the_tiling_draw_is_multiplicative_and_per_axis() -> None:
    """``repeat_jitter`` is a half-range on each factor, drawn separately, as ``PaintCfg.value`` is on a colour."""
    rows = _map_rows()
    entry = TextureCfg(pattern="stripes", repeat=(2.0, 4.0), repeat_jitter=0.5)
    cfg = AppearanceCfg(texture={"Vase": entry})
    cfg.verify()
    targets = texture_targets(cfg, rows, samplable=_samplable(rows))

    torch.manual_seed(11)
    drawn = sample_texture(cfg, targets, worlds=[0, 1])
    for state in drawn:
        assert 1.0 <= state.repeat[0] <= 3.0, state.repeat
        assert 2.0 <= state.repeat[1] <= 6.0, state.repeat
    assert {state.repeat for state in drawn} != {(2.0, 4.0)}, "a jitter of 0.5 must move the tiling"


def test_a_texture_draw_is_reproducible_from_the_seed() -> None:
    """An episode's map is a function of the trial's seed, exactly as its paint and its layout are."""
    rows = _map_rows()
    cfg = AppearanceCfg(texture={"Vase": TextureCfg(pattern="checker", repeat=(3.0, 1.0), repeat_jitter=0.4)})
    targets = texture_targets(cfg, rows, samplable=_samplable(rows))

    def draw():
        torch.manual_seed(5)
        return tuple((state.index, state.repeat) for state in sample_texture(cfg, targets, worlds=[0, 1]))

    first, second = draw(), draw()
    assert first == second
    assert first != tuple((state.index, (3.0, 1.0)) for state in sample_texture(cfg, targets, worlds=[0, 1]))


def test_a_map_is_only_drawn_for_the_environments_this_reset_covers() -> None:
    """A reset draws the map of the environments it covers and leaves the others the map they have."""
    rows = _map_rows()
    cfg = AppearanceCfg(texture={"Vase": TextureCfg(pattern="gradient")})
    targets = texture_targets(cfg, rows, samplable=_samplable(rows))
    assert [state.index for state in sample_texture(cfg, targets, worlds=[1])] == [120]
    assert sample_texture(cfg, targets, worlds=[]) == ()


def test_chance_is_the_probability_the_body_wears_a_drawn_map() -> None:
    """The level control, as a light's ``chance`` is: at 0 no episode draws one, at 1 every episode does."""
    rows = _map_rows()
    targets = texture_targets(
        AppearanceCfg(texture={"Vase": TextureCfg(pattern="checker", chance=0.0)}), rows, samplable=_samplable(rows)
    )
    cfg = AppearanceCfg(texture={"Vase": TextureCfg(pattern="checker", chance=0.0)})
    assert sample_texture(cfg, targets, worlds=[0, 1]) == ()

    surely = AppearanceCfg(texture={"Vase": TextureCfg(pattern="checker", chance=1.0)})
    drawn = sample_texture(surely, texture_targets(surely, rows, samplable=_samplable(rows)), worlds=[0, 1])
    assert [state.index for state in drawn] == [59, 120]


# ------------------------------------------------------------------ refusals


@pytest.mark.parametrize(
    ("texture", "fragment"),
    (
        ({"Vase": TextureCfg(pattern="plaid")}, "pattern must be one of"),
        ({"Vase": TextureCfg(chance=1.5)}, "chance is a probability"),
        ({"Vase": TextureCfg(pattern="asset", chance=0.5)}, "never lands"),
        ({"Vase": TextureCfg(repeat=(0.0, 1.0))}, "tiling factor"),
        ({"Vase": TextureCfg(repeat_jitter=1.0)}, "repeat_jitter"),
        ({"Vase": TextureCfg(size=1)}, "size is an edge"),
        ({"Vase": TextureCfg(squares=0)}, "squares counts"),
        ({"  ": TextureCfg(pattern="checker")}, "empty body expression"),
    ),
)
def test_a_texture_draw_outside_its_domain_is_refused(texture, fragment: str) -> None:
    """Every field is checked while the config is built, and ``pattern='asset'`` with a probability is a no-op."""
    _refused(AppearanceCfg(texture=texture), fragment)


def test_a_map_aimed_at_a_body_that_cannot_wear_one_is_refused() -> None:
    """A map lands on a mesh with UVs and nowhere else, so a flat body is refused by name rather than drawn on.

    The scene's table and cups are the case: a map on either would be a setting the tracer answers with white, and the
    useful sentence is which shapes *can* wear one.
    """
    rows = _map_rows()
    cfg = AppearanceCfg(texture={"Table": TextureCfg(pattern="checker")})
    with pytest.raises(ValueError, match="carry no UV set"):
        texture_targets(cfg, rows, samplable=_samplable(rows))

    with pytest.raises(ValueError, match="match no shape of the built scene"):
        texture_targets(
            AppearanceCfg(texture={"Trophy": TextureCfg(pattern="checker")}), rows, samplable=_samplable(rows)
        )


def test_a_held_texture_entry_refuses_nothing_even_on_a_flat_body() -> None:
    """An entry that asks for nothing is not a statement that never lands: it is a declaration a family can carry."""
    rows = _map_rows()
    cfg = AppearanceCfg(texture={"Table": TextureCfg()})
    assert texture_targets(cfg, rows, samplable=_samplable(rows)) == {"Table": ()}
    assert not cfg.stated(), "a held texture entry is not an appearance statement"


def test_a_held_texture_entry_for_an_object_the_scene_does_not_hold_is_not_refused() -> None:
    """The shipped case: the task declares the painted object's key whether or not its scene carries the object.

    A held entry asks for the map the body's own asset binds — it is the key a config file sets, declared ahead of the
    object — so a scene that holds no such shape has nothing to refuse. Matching before the held check made the task's
    own default refused the moment a config stated any *other* appearance, which is a run that cannot be collected.
    """
    rows = _rows()
    assert not [row for row in rows if "vase" in row.label.lower()], "this case needs a scene with no painted object"

    cfg = AppearanceCfg(paint={"Cup_": PaintCfg(hue_deg=25.0)}, texture=texture_entries("Vase"))
    assert cfg.stated(), "the paint is a statement, which is what makes the held entry get resolved at all"
    assert texture_targets(cfg, rows, samplable=()) == {"Vase": ()}
    assert paint_targets(cfg, rows), "and the paint still lands on the shapes it names"


def test_the_manifest_states_the_texture_draw() -> None:
    """The statement a dataset carries: which map a body may wear, how it tiles, and how often."""
    from tasks.spec import STATED_TEXTURE_FIELDS, stated_appearance

    cfg = AppearanceCfg(texture={"Vase": TextureCfg(pattern="stripes", chance=0.5, repeat=(2.0, 1.0))})
    stated = stated_appearance(cfg)["texture"]["Vase"]
    assert set(stated) == set(STATED_TEXTURE_FIELDS)
    assert stated["pattern"] == "stripes" and stated["chance"] == 0.5
    assert stated["repeat"] == [2.0, 1.0], "a tuple is stated as a list, because the manifest is JSON"
    assert stated_appearance(AppearanceCfg())["texture"] == {}
