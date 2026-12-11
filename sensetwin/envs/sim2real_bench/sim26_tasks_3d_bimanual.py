"""SenseTwin Sim-26 Bimanual 3D Vision Suite (D06-D08: Pen Capping, Fold Glasses, Hang Frame)."""
from __future__ import annotations

from .d06_pen_capping import task_3d_06_bimanual_pen_capping
from .d07_fold_glasses import task_3d_07_bimanual_fold_glasses
from .d08_hang_frame import task_3d_08_bimanual_hang_frame
from .harness import BenchTaskDef


def get_bimanual_3d_tasks() -> list[BenchTaskDef]:
    return [
        task_3d_06_bimanual_pen_capping(),
        task_3d_07_bimanual_fold_glasses(),
        task_3d_08_bimanual_hang_frame(),
    ]
