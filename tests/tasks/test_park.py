"""The park poses: where the objects wait while the plant's own servo is measured.

`ManipulationTaskEnv._settle_robot` steps the scene with the objects parked and **refuses** the pose it measured when an
episode ends while it runs, because a termination resets the scene and re-places the objects under the arm being
measured. `time_out` cannot fire — the episode clock is held at zero — and each family chooses its park so the success
predicate cannot latch, which leaves `object_dropped`: an object past `workspace_half_extent` from its environment's
origin, or below `min_height`, ends an episode.

That makes a park pose a **geometry** requirement rather than a taste, and one that fails *sometimes*: a parked object is
written at the height its family spawns it at, so it lands, and the landing can throw it. Measured by reading the object
poses where an episode that ends mid-settle is still standing — on entry to `_reset_idx` — a cup parked 0.02 m inside
the bound was 0.036 m outside it and 0.099 m above the table, which reset the scene mid-measurement and cost that scene
build its hold pose in roughly one run in eight. So a park holds :data:`tasks.env.PARK_WORKSPACE_MARGIN` between
**every** parked object and the bound — every cup, not only the one the drop check watches today, because which cup is
the target is sampled per episode.
"""

from __future__ import annotations

import pytest

from tasks.cube_plate.assets import OBJECT_NAMES as PLATE_OBJECTS
from tasks.cube_plate.cfg import CubePlateCfg
from tasks.cube_plate.env import PARK_XY, CubePlateEnv
from tasks.env import PARK_WORKSPACE_MARGIN
from tasks.kit import TABLE_CENTRE, TABLE_SIZE
from tasks.move_cup.assets import CUP_ASSET_NAMES, CUP_RADIUS, CupSpawnMode
from tasks.move_cup.cfg import MoveCupCfg
from tasks.move_cup.env import CUP_PARK_X, CUP_PARK_Y, MoveCupEnv

ARM_EXCURSION_X: tuple[float, float] = (0.32, 0.39)
"""Where the tool travels between the arm's reset pose and the pose its servo holds, in the environment frame [m].

Measured on this plant, and the reason the cups wait on the table's far side at all: quoted from
:data:`~tasks.move_cup.env.CUP_PARK_Y`.
"""

ARM_EXCURSION_Y: float = 0.03
"""How far aside of that line the tool strays, as an absolute value [m]; see :data:`ARM_EXCURSION_X`."""


class _StandIn:
    """The fields a family's ``_park_poses`` reads, so that a park can be asked for without building a scene."""

    def __init__(self, cfg, object_names) -> None:
        self.cfg = cfg
        self.object_names = object_names
        self.device = "cpu"


def _parks() -> list:
    """Every park this repository ships: what it belongs to, its poses, and its own drop check's parameters."""
    cases = []
    for mode in CupSpawnMode:
        cfg = MoveCupCfg(cup_spawn_mode=mode.value)
        cases.append(
            pytest.param(
                f"move_cup/{mode.value}",
                MoveCupEnv._park_poses(_StandIn(cfg, CUP_ASSET_NAMES)),
                cfg.terminations.cup_dropped.params,
                id=f"move_cup-{mode.value}",
            )
        )
    cfg = CubePlateCfg()
    cases.append(
        pytest.param(
            "cube_plate",
            CubePlateEnv._park_poses(_StandIn(cfg, PLATE_OBJECTS)),
            cfg.terminations.cube_dropped.params,
            id="cube_plate",
        )
    )
    return cases


@pytest.mark.parametrize("family, poses, params", _parks())
def test_no_parked_object_can_leave_the_workspace_that_ends_an_episode(family, poses, params) -> None:
    """A parked object stays a margin inside the bound, and above the floor, that the drop check ends an episode for.

    The margin is not slack. A parked object is written at its spawn height, so it *lands* when it is parked, and the
    landing can throw it several centimetres: a park that only just satisfies the bound satisfies it only on the runs
    where nothing is thrown, which is a scene build that fails now and then for no visible reason.
    """
    half_extent = float(params["workspace_half_extent"])
    min_height = float(params["min_height"])
    assert poses.shape[1] == 3, f"{family}'s park poses are (n, 3) positions, got {tuple(poses.shape)}"
    for slot, (x, y, z) in enumerate(poses.tolist()):
        reach = max(abs(x), abs(y))
        assert reach <= half_extent - PARK_WORKSPACE_MARGIN, (
            f"{family}'s object {slot} waits {reach:.3f} m from its environment's origin, only "
            f"{half_extent - reach:.3f} m inside the {half_extent:.1f} m bound `object_dropped` ends an episode for; a "
            f"park keeps {PARK_WORKSPACE_MARGIN:.2f} m, because an object its own landing throws leaves where it was put"
        )
        assert z > min_height, (
            f"{family}'s object {slot} waits at {z:.3f} m, below the {min_height:.3f} m that ends an episode for it"
        )


def test_the_cups_park_is_still_staggered_and_still_clear_of_the_arm() -> None:
    """The three other reasons the cups' columns are where they are, which moving them inboard could have eaten.

    The **stagger** is what keeps the success predicate from latching over a settle of ~140 control steps; the far side
    of the table is what keeps the cups out of the arm's own excursion; and the park has to be *on* the table, not past
    its edge. Each is pinned as a requirement, and the poses a family actually hands the settle are read back against
    the constants, so a column hardcoded in ``_park_poses`` cannot drift away from the one this file holds to the bound.
    """
    stride = {round(second - first, 4) for first, second in zip(CUP_PARK_X, CUP_PARK_X[1:])}
    assert len(CUP_PARK_X) == len(CUP_ASSET_NAMES), "the park carries one column per cup"
    assert stride == {0.13}, f"the stagger between two parked cups is {sorted(stride)} m"

    assert min(CUP_PARK_X) - ARM_EXCURSION_X[1] >= 0.20, (
        f"the nearest cup waits {min(CUP_PARK_X):.2f} m out, {min(CUP_PARK_X) - ARM_EXCURSION_X[1]:.2f} m past where "
        f"the tool travels"
    )
    assert CUP_PARK_Y - ARM_EXCURSION_Y >= 0.25, f"the cups wait {CUP_PARK_Y:.2f} m aside of an arm that strays 0.03 m"

    far_x = TABLE_CENTRE[0] + 0.5 * TABLE_SIZE[0]
    far_y = TABLE_CENTRE[1] + 0.5 * TABLE_SIZE[1]
    assert CUP_PARK_Y + CUP_RADIUS <= far_y, f"the cups' park row overhangs the table's edge at {far_y:.2f} m"
    for x in CUP_PARK_X:
        assert x + CUP_RADIUS <= far_x, f"a cup parked at {x:.2f} m overhangs the table's edge at {far_x:.2f} m"

    cfg = MoveCupCfg(cup_spawn_mode=CupSpawnMode.USD.value)
    cups = MoveCupEnv._park_poses(_StandIn(cfg, CUP_ASSET_NAMES))
    assert [round(float(row[0]), 4) for row in cups] == list(CUP_PARK_X), (
        "the settle parks the cups where CUP_PARK_X says, and this file is what holds CUP_PARK_X to the bound"
    )
    assert {round(float(row[1]), 4) for row in cups} == {CUP_PARK_Y}

    pair = CubePlateEnv._park_poses(_StandIn(CubePlateCfg(), PLATE_OBJECTS))
    assert [(round(float(row[0]), 4), round(float(row[1]), 4)) for row in pair] == list(PARK_XY), (
        "the settle parks the cube and the plate where PARK_XY says"
    )
