"""Offline packing acceptance and the state schema (docs/02-tasks §14)."""

import math

from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import Conditions, workbench_spec


class EggCartonTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(
            cfg,
            state_dim=45,
            state_terms=("scene_state",),
            success_kind="egg_carton",
            objects=("egg_0", "egg_1", "egg_2", "carton"),
            extra={
                "target_eggs": 3,
                "cavity_centers": cfg.cavity_centers,
                "initial_egg_orientation": "upright",
                "staging": "physical_cups",
                "lid_closed_deg": cfg.lid_closed_deg,
                "lid_speed_max": cfg.lid_speed_max,
                "seat_xy_tolerance": cfg.seat_xy_tolerance,
                "seat_z_range": cfg.seat_z_range,
                "egg_tilt_max_deg": cfg.egg_tilt_max_deg,
            },
        )

    def success_check(self, state):
        v = state.task_values
        return Conditions(
            {
                "distinct_pockets": v.get("occupied", 0) >= 3,
                "eggs_seated": v.get("seated", 0) >= 3,
                "lid_closed": abs(v.get("lid_angle", float("inf")))
                <= math.radians(self.cfg.lid_closed_deg),
                "settled": v.get("max_egg_speed", float("inf"))
                < self.cfg.success_max_object_speed
                and v.get("lid_speed", float("inf")) < self.cfg.lid_speed_max,
            }
        )
