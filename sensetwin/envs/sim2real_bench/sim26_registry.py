"""Unified SenseTwin Sim-26 Benchmark Registry (8 Tactile + 8 3D + 5 Audio + 5 Omni = 26 tasks; 17 1-arm + 9 2-arm)."""
from __future__ import annotations

from typing import Any

from .harness import BenchTaskDef
from .usd_override import resolve_prop_usd


def _wrap_usd_slots(task: BenchTaskDef, slot_map: dict[str, tuple[str, str]]) -> BenchTaskDef:
    """Attach non-destructive `configs/sim2real_usd_overrides.yaml` hot-swap to any existing BenchTaskDef."""
    orig_build = task.build_entities
    orig_var = task.build_entities_variant

    def _apply(ents: dict[str, Any]) -> dict[str, Any]:
        for key, (slot_name, anchor) in slot_map.items():
            if key in ents and hasattr(ents[key], "spawn") and hasattr(ents[key].spawn, "usd_path"):
                prim_name = str(ents[key].prim_path).rsplit("/", 1)[-1]
                kin = bool(getattr(ents[key].spawn.rigid_props, "kinematic_enabled", False))
                ents[key].spawn.usd_path = resolve_prop_usd(
                    task.task_id,
                    slot_name,
                    ents[key].spawn.usd_path,
                    prim_name=prim_name,
                    anchor=anchor,
                    kinematic=kin,
                )
        return ents

    task.build_entities = lambda: _apply(orig_build())
    if orig_var is not None:
        task.build_entities_variant = lambda vid=0: _apply(orig_var(vid))
    return task


def get_tactile_sim26_tasks() -> list[BenchTaskDef]:
    from .tac_01_fragile_chip import task_tac_01_fragile_chip
    from .tac_02_automotive_connector import task_tac_02_automotive_connector
    from .tac_03_tilt_whiteboard_wipe import task_tac_03_tilt_whiteboard_wipe
    from .tac_04_lightbulb_screw import task_tac_04_lightbulb_screw
    from .tac_05_card_swipe import task_tac_05_card_swipe
    from .tac_06_bimanual_zipper import task_tac_06_bimanual_zipper
    from .tac_07_bimanual_damped_box import task_tac_07_bimanual_damped_box
    from .tac_08_bimanual_bottle_cap import task_tac_08_bimanual_bottle_cap

    return [
        _wrap_usd_slots(task_tac_01_fragile_chip(), {"target_mat": ("target_mat", "bottom")}),
        _wrap_usd_slots(task_tac_02_automotive_connector(), {"base": ("base_jig", "bottom"), "plug": ("plug", "bottom")}),
        _wrap_usd_slots(task_tac_03_tilt_whiteboard_wipe(), {"board": ("whiteboard", "bottom"), "eraser": ("eraser", "bottom")}),
        _wrap_usd_slots(task_tac_04_lightbulb_screw(), {"socket": ("socket", "bottom"), "bulb": ("bulb", "bottom")}),
        task_tac_05_card_swipe(),
        _wrap_usd_slots(task_tac_06_bimanual_zipper(), {"pouch": ("pouch", "bottom"), "slider": ("slider", "bottom")}),
        _wrap_usd_slots(task_tac_07_bimanual_damped_box(), {"base": ("base", "bottom"), "lid": ("lid", "bottom")}),
        task_tac_08_bimanual_bottle_cap(),
    ]


def get_geometric_sim26_tasks() -> list[BenchTaskDef]:
    from .sim26_tasks_3d_bimanual import get_bimanual_3d_tasks
    from .sim26_tasks_3d_single import get_single_3d_tasks

    return get_single_3d_tasks() + get_bimanual_3d_tasks()


def get_acoustic_sim26_tasks() -> list[BenchTaskDef]:
    from .sim26_tasks_audio import get_audio_sim26_tasks

    return get_audio_sim26_tasks()


def get_omni_sim26_tasks() -> list[BenchTaskDef]:
    from .sim26_tasks_omni import get_omni_sim26_tasks

    return get_omni_sim26_tasks()


def sim26_tasks_by_track() -> dict[str, list[BenchTaskDef]]:
    tracks = {
        "geometric": get_geometric_sim26_tasks(),
        "tactile": get_tactile_sim26_tasks(),
        "acoustic": get_acoustic_sim26_tasks(),
        "omni": get_omni_sim26_tasks(),
    }
    for tasks in tracks.values():
        for task in tasks:
            task.timed_waypoints = True
    return tracks


def sim26_all_tasks() -> dict[str, BenchTaskDef]:
    by_track = sim26_tasks_by_track()
    out: dict[str, BenchTaskDef] = {}
    for track_tasks in by_track.values():
        for t in track_tasks:
            if t.task_id in out:
                raise ValueError(f"Duplicate runtime task ID {t.task_id!r}")
            out[t.task_id] = t
    return out
