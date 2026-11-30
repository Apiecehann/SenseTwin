"""The paint: the colour draw about a shape's authored row, and the refusals that statement answers for.

`tests/tasks/test_appearance.py` holds the statement and the rig; this is the first of the two per-shape arrays the
tracer reads, the colour row, and `test_appearance_texture.py` is the map it multiplies into that row."""

from __future__ import annotations

import pytest
import torch

from deps import srgb_to_linear
from tasks.appearance import (
    AppearanceCfg,
    LightCfg,
    LightDrawCfg,
    LightingCfg,
    PaintCfg,
    paint_entries,
    paint_targets,
    sample_lighting,
    sample_paint,
)

from _appearance_scene import AUTHORED, _refused, _rows


# ------------------------------------------------------------------ the paint


def test_every_painted_body_matches_by_a_case_insensitive_substring_of_the_label() -> None:
    """The expression is matched the way the contact callbacks match a body, and an unmatched one is refused."""
    cfg = AppearanceCfg(paint=paint_entries("cup_", "table"))
    targets = paint_targets(cfg, _rows())
    assert [len(targets["cup_"]), len(targets["table"])] == [2, 1]
    assert {row.world for row in targets["cup_"]} == {0, 1}

    with pytest.raises(ValueError, match="match no shape"):
        paint_targets(AppearanceCfg(paint=paint_entries("Plate")), _rows())


def test_paint_is_drawn_about_the_authored_colour_and_only_in_the_environments_reset() -> None:
    """The draw is a jitter about what the shape was built with, per environment, and nothing else moves."""
    cfg = AppearanceCfg(paint={"Cup_": PaintCfg(value=0.5)})
    cfg.verify()
    targets = paint_targets(cfg, _rows())
    generator = torch.Generator().manual_seed(5)
    painted = sample_paint(cfg, targets, worlds=[0], generator=generator)
    assert [row.index for row in painted] == [45], "a reset of environment 0 paints that environment alone"
    # The value range is a **linear** one: the row is decoded, drawn about, and encoded back, so the ratio of the
    # decoded channels is the factor that was drawn and not a gamma accident.
    for drawn, authored in zip(painted[0].colour, AUTHORED):
        ratio = srgb_to_linear(drawn) / srgb_to_linear(authored)
        assert 0.5 - 1e-6 <= ratio <= 1.5 + 1e-6, f"a value draw of 0.5 gave a factor of {ratio:.3f}"


def test_a_hue_draw_moves_the_colour_without_moving_its_level() -> None:
    """A hue range is the axis that changes which colour an object is, and it is drawn rather than fixed."""
    cfg = AppearanceCfg(paint={"Cup_": PaintCfg(hue_deg=180.0)})
    cfg.verify()
    targets = paint_targets(cfg, _rows())
    generator = torch.Generator().manual_seed(5)
    palette = [sample_paint(cfg, targets, worlds=[0], generator=generator)[0].colour for _ in range(50)]
    assert len(set(palette)) > 1, "a 180-degree hue range drew one colour 50 times"
    assert any(colour[2] > colour[0] for colour in palette), "a half-turn of hue never put blue ahead of red"


def test_a_held_paint_entry_draws_nothing_at_all() -> None:
    """Zero ranges are a held colour: the row would be rewritten with what it already holds."""
    cfg = AppearanceCfg(paint={"Cup_": PaintCfg()})
    targets = paint_targets(cfg, _rows())
    assert sample_paint(cfg, targets, worlds=[0, 1]) == ()
    assert cfg.stated() is False


def test_the_draw_is_reproducible_from_a_seed() -> None:
    """Two draws from one seed are one draw: an episode's appearance follows from the trial's seed."""
    cfg = AppearanceCfg(
        lighting=LightingCfg(
            enabled=True,
            lights={
                "key": LightCfg(kind="directional", draw=LightDrawCfg(direction_deg=40.0, chance=0.7)),
                "lamp": LightCfg(kind="spot", position=(0.5, 0.0, 1.6), draw=LightDrawCfg(position=(0.2, 0.2, 0.1))),
            },
        ),
        paint={"Cup_": PaintCfg(hue_deg=30.0, saturation=0.4, value=0.3)},
    )
    cfg.verify()
    targets = paint_targets(cfg, _rows())

    def draw() -> tuple:
        generator = torch.Generator().manual_seed(23)
        return (
            sample_lighting(cfg.lighting, worlds=[0, 1], generator=generator),
            sample_paint(cfg, targets, worlds=[0, 1], generator=generator),
        )

    first, second = draw(), draw()
    assert first == second
    assert first != (
        sample_lighting(cfg.lighting, worlds=[0, 1], generator=torch.Generator().manual_seed(24)),
        first[1],
    )


def test_what_a_run_states_about_its_appearance_is_in_the_task_manifest() -> None:
    """A collection whose lighting wanders is not the one under a fixed light, and `spec_hash` is what says so.

    The argument the camera lenses already make, one subject over: a dataset keys off the task's manifest, so a
    statement that changed the frames but not the manifest would leave two datasets indistinguishable a year later.
    """
    import json

    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask

    plain = MoveCupTask(MoveCupCfg()).spec
    stated = MoveCupTask(
        MoveCupCfg(
            appearance=AppearanceCfg(
                lighting=LightingCfg(
                    enabled=True,
                    lights={"key": LightCfg(kind="directional", draw=LightDrawCfg(direction_deg=30.0))},
                ),
                paint={"Cup_": PaintCfg(hue_deg=25.0)},
            )
        )
    ).spec

    assert plain.metadata["appearance"]["enabled"] is False, "a task that varies nothing says so rather than nothing"
    assert plain.metadata["appearance"]["lights"]["key"]["direction"] == [-1.0, 1.0, -1.0]
    assert stated.metadata["appearance"]["enabled"] is True
    assert stated.metadata["appearance"]["lights"]["key"]["draw"]["direction_deg"] == 30.0
    assert stated.metadata["appearance"]["paint"]["Cup_"]["hue_deg"] == 25.0
    assert stated.spec_hash() != plain.spec_hash()
    # The manifest is JSON-able, because a recording writes it as one document.
    assert json.loads(json.dumps(stated.metadata))["appearance"]["lights"]["key"]["draw"]["aim"] == "held"


# ------------------------------------------------------------------ refusals


@pytest.mark.parametrize(
    ("paint", "fragment"),
    (
        ({"Cup_": PaintCfg(hue_deg=360.0)}, "hue_deg"),
        ({"Cup_": PaintCfg(saturation=1.0)}, "saturation"),
        ({"Cup_": PaintCfg(value=-0.1)}, "value"),
        ({"  ": PaintCfg(hue_deg=10.0)}, "empty body expression"),
    ),
)
def test_a_paint_draw_outside_its_domain_is_refused(paint, fragment: str) -> None:
    """A range is a fraction or an angle, and one outside its domain is a mistake in the statement."""
    _refused(AppearanceCfg(paint=paint), fragment)
