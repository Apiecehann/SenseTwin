"""What more than one move-cup geometry file opens with: the spawn modes and the config helper.

`tests/tasks/test_move_cup_mode_geometry.py` and the two files beside it judge the approach and the grasp height, the
grip width and the press, and the objects each mode spawns, separately --- so the spawn-mode tuple two of them are
parametrized over and the `_cfg` builder two of them call live here rather than being restated in each, because a
test module does not import another.
"""

from __future__ import annotations

from tasks.move_cup.assets import CupSpawnMode
from tasks.move_cup.cfg import MoveCupCfg


MODES = (CupSpawnMode.CUBE, CupSpawnMode.PROXY, CupSpawnMode.USD)


def _cfg(mode: CupSpawnMode) -> MoveCupCfg:
    """Builds a task config in a spawn mode.

    Args:
        mode: How cups are spawned.

    Returns:
        The config.
    """
    return MoveCupCfg(cup_spawn_mode=str(mode))
