"""The appearance a run draws: the light rig, the paint, and every refusal.

The pure half of the feature — `tasks/appearance.py` reads no scene and builds nothing — so the whole draw policy is
tested here, on rows written by hand, and `tests/integration/test_appearance_render.py` holds the live renderer to the
numbers this module's docstrings quote.

What matters about the draw is that it is **reproducible** and **inert when nothing is stated**: an episode's appearance
is a function of the trial's seed (the runner's `torch.manual_seed` per trial), and a task that says nothing about its
appearance consumes no randomness at all, which is what keeps every collection taken before this feature valid.

**This file is the statement and the rig; the subject is split across the files beside it.** The paint is
`test_appearance_paint.py`, the map and the tiling draw `test_appearance_texture.py`, the sky `test_appearance_sky.py`,
and the hand-written shape rows and the refusal helper all of them open with are `_appearance_scene.py`."""

from __future__ import annotations

import math

import pytest
import torch

from hardware.sensors.appearance import LIGHT_KINDS, MapState
from tasks.appearance import (
    LIGHT_RESAMPLE_MODES,
    AppearanceCfg,
    LightCfg,
    LightDrawCfg,
    LightingCfg,
    PaintCfg,
    draws_lighting,
    sample_lighting,
)

from _appearance_scene import _refused


def _rig(**light: object) -> LightingCfg:
    """Returns a one-light rig with the given fields on that light."""
    return LightingCfg(enabled=True, lights={"key": LightCfg(kind="directional", **light)})


def _angle(first, second) -> float:
    """Returns the angle between two directions [deg], whatever their lengths."""
    one = [float(value) for value in first]
    two = [float(value) for value in second]
    norm_one = math.sqrt(sum(value * value for value in one))
    norm_two = math.sqrt(sum(value * value for value in two))
    cosine = sum(a * b for a, b in zip(one, two)) / (norm_one * norm_two)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


# ------------------------------------------------------------------ inert by default


def test_an_untouched_appearance_states_nothing_and_draws_nothing() -> None:
    """The feature is off until a range is set: no statement, no draw, no randomness consumed."""
    cfg = AppearanceCfg()
    assert cfg.stated() is False
    assert PaintCfg().held() is True
    # And the rig's own default states one light on and one off, so turning the feature on is one light's worth of
    # level rather than two: the tracer has no intensity, and two lights on one surface clip.
    assert cfg.lighting.enabled is False
    assert cfg.lighting.lights["key"].draw.chance == 1.0
    assert cfg.lighting.lights["lamp"].draw.chance == 0.0


def test_a_task_config_carries_the_bodies_its_own_family_builds() -> None:
    """The paint keys are declared where the objects are: the kit's table plus the family's own, all inert."""
    from tasks.cube_plate.cfg import CubePlateCfg
    from tasks.move_cup.cfg import MoveCupCfg

    cups = MoveCupCfg().appearance
    assert set(cups.paint) == {"Table", "Cup_"}
    assert all(entry.held() for entry in cups.paint.values())
    assert cups.stated() is False, "a task that names no range draws nothing at all"

    plate = CubePlateCfg().appearance
    assert set(plate.paint) == {"Table", "Cube", "Plate"}
    assert all(entry.held() for entry in plate.paint.values())
    assert plate.stated() is False


# ------------------------------------------------------------------ the rig


def test_a_held_direction_is_the_stated_one_and_a_cone_draw_stays_inside_it() -> None:
    """A zero range holds the light; a non-zero one draws inside the cone and does not sit on its axis."""
    held = sample_lighting(_rig(draw=LightDrawCfg(direction_deg=0.0)), worlds=[0])
    assert len(held) == 1 and held[0].world is None
    assert held[0].kind == "directional"
    assert _angle(held[0].direction, (-1.0, 1.0, -1.0)) == pytest.approx(0.0, abs=1e-9)
    assert sum(value * value for value in held[0].direction) == pytest.approx(1.0, abs=1e-9)

    half = 25.0
    generator = torch.Generator().manual_seed(7)
    angles = [
        _angle(
            sample_lighting(_rig(draw=LightDrawCfg(direction_deg=half)), worlds=[0], generator=generator)[0].direction,
            (-1.0, 1.0, -1.0),
        )
        for _ in range(200)
    ]
    assert max(angles) <= half + 1e-6, f"a draw reached {max(angles):.3f} deg inside a {half} deg cone"
    # Uniform over the cone's solid angle puts most draws off the axis, and none of them exactly on it.
    assert min(angles) > 1.0, f"every draw sat within {min(angles):.3f} deg of the axis"


def test_aiming_re_points_a_lamp_at_the_goal_after_the_position_draw() -> None:
    """The two halves of "move the lamp, keep it pointed at the workspace": a moved position, a direction onto the aim."""
    cfg = LightingCfg(
        enabled=True,
        aim_point=(0.5, 0.0, 0.0),
        lights={
            "lamp": LightCfg(
                kind="spot",
                position=(0.5, 0.0, 1.6),
                direction=(0.0, 0.0, -1.0),
                draw=LightDrawCfg(position=(0.2, 0.2, 0.2), aim="centre"),
            )
        },
    )
    AppearanceCfg(lighting=cfg).verify()
    generator = torch.Generator().manual_seed(11)
    rig = sample_lighting(cfg, worlds=[0, 1], generator=generator)
    assert [light.world for light in rig] == [0, 1]
    for light in rig:
        for axis, stated in enumerate((0.5, 0.0, 1.6)):
            assert abs(light.position[axis] - stated) <= 0.2 + 1e-6
        to_aim = [cfg.aim_point[axis] - light.position[axis] for axis in range(3)]
        assert _angle(light.direction, to_aim) == pytest.approx(0.0, abs=1e-6)
        assert light.direction[2] < 0.0, "a lamp 1.6 m up aiming at the table points downwards"


def test_a_spot_is_one_light_per_environment_and_a_directional_is_one_for_the_scene() -> None:
    """The rig's length is the tracer array's: a position is in an environment's frame, a direction is not."""
    cfg = LightingCfg(
        enabled=True,
        lights={
            "key": LightCfg(kind="directional"),
            "lamp": LightCfg(kind="spot", position=(0.5, 0.0, 1.6), draw=LightDrawCfg(aim="centre")),
        },
    )
    rig = sample_lighting(cfg, worlds=[0, 1, 2])
    assert [(light.name, light.world) for light in rig] == [("key", None), ("lamp", 0), ("lamp", 1), ("lamp", 2)]


def test_the_rigs_level_is_the_probability_a_light_is_on() -> None:
    """On/off is the tracer's only brightness control, so the probability is what randomises an episode's level."""
    cfg = LightingCfg(
        enabled=True,
        lights={"key": LightCfg(kind="directional", draw=LightDrawCfg(chance=0.0))},
    )
    assert sample_lighting(cfg, worlds=[0])[0].active is False
    cfg.lights["key"].draw.chance = 1.0
    assert sample_lighting(cfg, worlds=[0])[0].active is True
    cfg.lights["key"].draw.chance = 0.5
    generator = torch.Generator().manual_seed(3)
    draws = [sample_lighting(cfg, worlds=[0], generator=generator)[0].active for _ in range(400)]
    share = sum(draws) / len(draws)
    assert 0.4 < share < 0.6, f"a coin at 0.5 landed {share:.3f} of the time over 400 draws"


def test_the_rig_is_redrawn_when_the_mode_says_so() -> None:
    """`wave` is once per flight of trials and `run` is once; a disabled rig is never drawn."""
    wave = LightingCfg(enabled=True, mode="wave")
    assert draws_lighting(wave, worlds=[0], drawn=False) is True
    assert draws_lighting(wave, worlds=[0], drawn=True) is True
    assert draws_lighting(wave, worlds=[1, 2], drawn=False) is False, "a wave's lighting is its leader's draw"

    run = LightingCfg(enabled=True, mode="run")
    assert draws_lighting(run, worlds=[0, 1], drawn=False) is True
    assert draws_lighting(run, worlds=[0], drawn=True) is False

    assert draws_lighting(LightingCfg(enabled=False), worlds=[0], drawn=False) is False
    assert draws_lighting(LightingCfg(enabled=True), worlds=[], drawn=False) is False
    assert set(LIGHT_RESAMPLE_MODES) == {"run", "wave"}


# ------------------------------------------------------------------ refusals


def _refused_rig(lighting: LightingCfg, fragment: str) -> None:
    """Asserts that `verify` refuses a one-light rig, naming `fragment`."""
    _refused(AppearanceCfg(lighting=lighting), fragment)


def test_a_light_that_contradicts_its_own_kind_is_refused_by_name() -> None:
    """A directional light has no position to read and none to aim from, so both settings are refused."""
    _refused_rig(_rig(position=(1.0, 0.0, 2.0)), "would never land")
    _refused_rig(_rig(draw=LightDrawCfg(position=(0.1, 0.0, 0.0))), "would never land")
    _refused_rig(_rig(draw=LightDrawCfg(aim="centre")), "aiming is a spot's")
    # And the same fields are the ones a spot reads, so a spot with them is accepted.
    spot = AppearanceCfg(
        lighting=LightingCfg(
            enabled=True,
            lights={
                "lamp": LightCfg(
                    kind="spot",
                    position=(0.5, 0.0, 1.6),
                    draw=LightDrawCfg(aim="centre", position=(0.1, 0.1, 0.1)),
                )
            },
        )
    )
    spot.verify()


def test_an_aimed_cone_and_an_aim_at_the_lamps_own_feet_are_refused() -> None:
    """Two answers to which way a light points, and a direction that would be the zero vector."""
    _refused(
        AppearanceCfg(
            lighting=LightingCfg(
                enabled=True,
                lights={
                    "lamp": LightCfg(
                        kind="spot",
                        position=(0.5, 0.0, 1.6),
                        draw=LightDrawCfg(aim="centre", direction_deg=10.0),
                    )
                },
            )
        ),
        "one answer too many",
    )
    _refused(
        AppearanceCfg(
            lighting=LightingCfg(
                enabled=True,
                aim_point=(0.5, 0.0, 1.6),
                lights={
                    "lamp": LightCfg(kind="spot", position=(0.5, 0.0, 1.6), draw=LightDrawCfg(aim="centre"))
                },
            )
        ),
        "zero vector",
    )


@pytest.mark.parametrize(
    ("lighting", "fragment"),
    (
        (LightingCfg(mode="per-frame"), "lighting.mode"),
        (LightingCfg(lights={"key": LightCfg(kind="area")}), "kind must be one of"),
        (LightingCfg(lights={"key": LightCfg(direction=(0.0, 0.0, 0.0))}), "zero vector"),
        (LightingCfg(lights={"key": LightCfg(draw=LightDrawCfg(chance=1.5))}), "probability"),
        (LightingCfg(lights={"key": LightCfg(draw=LightDrawCfg(direction_deg=200.0))}), "half-angle"),
        (LightingCfg(lights={"key": LightCfg(draw=LightDrawCfg(direction_deg=-1.0))}), "half-angle"),
        (LightingCfg(lights={"key": LightCfg(draw=LightDrawCfg(position=(-0.1, 0.0, 0.0)))}), "half-range per axis"),
        (LightingCfg(lights={"key": LightCfg(draw=LightDrawCfg(aim="gaze"))}), "draw.aim must be one of"),
    ),
)
def test_a_rig_the_tracer_could_not_shade_with_is_refused_at_config_time(lighting, fragment: str) -> None:
    """Every refusal names the light and the field, while the config is built rather than at the first frame."""
    _refused(AppearanceCfg(lighting=lighting), fragment)


def test_the_two_kinds_are_the_tracers_own() -> None:
    """The names this module states are the tracer's two members, and nothing else is shadeable."""
    assert set(LIGHT_KINDS) == {"directional", "spot"}
