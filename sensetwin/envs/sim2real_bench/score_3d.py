"""Dispatch the registered 3D tasks to episode-local evidence collectors."""

from .benchmark_scoring import Tracker
from .score_3d_dual import Frame, Glasses, Markers
from .score_3d_flower import Flower
from .score_3d_single import Book, Cabinet, Mug, Stack


def make_tracker(ctx):
    from . import d02_hang, d05_flower_vase

    check = ctx.task.check_success
    # Legacy mug and studio rose probes share IDs with registered tasks.
    if check is d02_hang.check:
        return Mug()
    if check is d05_flower_vase.check:
        return Flower()
    observers = {
        "3d_01_stack_blocks_three": Stack,
        "3d_03_roofed_bookshelf": Book,
        "3d_04_cabinet_door_place": Cabinet,
        "3d_06_bimanual_pen_capping": Markers,
        "3d_07_bimanual_fold_glasses": Glasses,
        "3d_08_bimanual_hang_frame": Frame,
    }
    return observers.get(ctx.task.task_id, Tracker)()
