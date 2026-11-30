"""Fruit task acceptance and recorded state schema (docs/02-tasks §14)."""

from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import Conditions, workbench_spec


class SliceFruitTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(
            cfg,
            state_dim=124,
            state_terms=("scene_state",),
            success_kind="fruit_sliced",
            objects=("knife", *(f"piece_{i}" for i in range(8))),
            extra={
                "fruit": "banana",
                "slice_planes": 7,
                "fracture_model": "presegmented rigid pieces",
                "plane_tolerance": cfg.plane_tolerance,
                "blade_alignment_deg": cfg.blade_alignment_deg,
                "flesh_radius": cfg.flesh_radius,
                "board_top": cfg.board_top,
                "depth_past_center": cfg.depth_past_center,
                "food_settle_speed": cfg.food_settle_speed,
                "press_vz_max": cfg.press_vz_max,
            },
        )

    def success_check(self, state):
        v = state.task_values
        return Conditions(
            {
                "all_planes_cut": v.get("cut_planes", 0) == 7,
                "all_pieces_on_board": v.get("pieces_on_board", 0) == 8,
                "settled": v.get("max_piece_speed", float("inf"))
                < self.cfg.success_max_object_speed,
            }
        )
