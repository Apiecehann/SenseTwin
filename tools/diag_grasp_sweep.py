"""The grasp-height sweep: several heights, several episodes each, in one environment.

``report_sweep`` re-derives the closed width for each height and prints a row per height, ``_closed_width_for`` is
that derivation through the task's own radius rule, and ``_median`` is the convention its columns use. It sits beside
the tool because the tool's ``main`` keeps the sequence of its stages and calls each one.
"""

from __future__ import annotations

import sys

from control.scripted import PickPlaceScriptedController
from tasks.move_cup.env import MoveCupEnv
from tools.diag_grasp_cycle import PALM_CONTACT_FORCE, _Scene
from tools.diag_grasp_run import run_cycles


def report_sweep(
    env: MoveCupEnv, scene: _Scene, controller: PickPlaceScriptedController, heights: list[float], episodes: int, seed: int
) -> bool:
    """Compares grasp heights over several episodes each, in one environment.

    The controller reads ``grasp_z_offset`` from the config *every step*, so heights can be compared without rebuilding the
    scene — which matters because the build dominates the cost of a single episode and a comparison needs repeats.

    Args:
        env: The environment.
        scene: The resolved scene handles.
        controller: The scripted controller.
        heights: Grasp heights to compare, as offsets above the cup's origin [m].
        episodes: Episodes per height.
        seed: The run's ``--seed``, for the per-cycle layout pinning.

    Returns:
        Whether every episode at every height succeeded.
    """
    from tasks.move_cup.cfg import GRIPPER_JOINTS

    print(f"{'grasp_z':>8} {'width':>7} {'ok':>4} {'touched':>8} {'grasp':>7} {'palm':>6} {'blew up':>8} "
          f"{'lift med':>9} {'lift best':>10} {'carry med':>10} {'peak F':>8}")
    everything = True
    poisoned: str | None = None
    for height in heights:
        # The closed width is re-derived for *each* height, not left at the value the task derived from its default.
        # The two are not independent: the width is `radius(grasp_z) - interference`, so the reference cup's radius
        # falls from 34.0 mm at 0.1025 to 30.6 mm at 0.0700, and holding the width fixed would vary the commanded
        # interference from 4.0 mm to 0.6 mm across the sweep. That is a different experiment - it compares approach
        # heights at a constant width command rather than the task configurations a changed default would produce -
        # and it is the confound that made an earlier version of this table unreadable.
        width = _closed_width_for(env, height)
        env.cfg.grasp_z_offset = float(height)
        env.cfg.gripper_closed_q = width
        env.cfg.actions.gripper_action.closed_expr = {GRIPPER_JOINTS: width}
        if poisoned is not None:
            print(f"          (WARNING: measured after a blown-up episode at {poisoned}; see the note below)")
        cycles = run_cycles(scene, controller, episodes, seed)
        successes = sum(cycle.success for cycle in cycles)
        everything = everything and successes == episodes
        lifts = sorted(cycle.cup_lift for cycle in cycles)
        carries = sorted(cycle.cups_carried for cycle in cycles)
        touched = sum(1 for cycle in cycles if cycle.peak_force > 0.0)
        grabbed = sum(cycle.grasped for cycle in cycles)
        palms = sum(1 for cycle in cycles if cycle.palm_force > PALM_CONTACT_FORCE)
        blown = sum(1 for cycle in cycles if cycle.blown_up is not None)
        if blown and poisoned is None:
            poisoned = f"{height:.4f}"
        print(
            f"{height:8.4f} {width * 1000:6.2f}m {successes:>2}/{len(cycles):<2} {touched:>5}/{len(cycles):<2} "
            f"{grabbed:>4}/{len(cycles):<2} {palms:>3}/{len(cycles):<2} {blown:>8} "
            f"{_median(lifts) * 1000:8.1f}mm {lifts[-1] * 1000:9.1f}mm {_median(carries) * 1000:9.1f}mm "
            f"{max(cycle.peak_force for cycle in cycles):7.1f}N"
        )
        for cycle in cycles:
            if cycle.blown_up is not None:
                print(f"          (abandoned: {cycle.blown_up})")
    if poisoned is not None:
        print(
            f"\n  WARNING: an episode at grasp_z {poisoned} left the representable range, and every height measured "
            f"after it in this process may be unreliable - a sweep shares one physics environment across all its "
            f"heights. Run one height per process (they parallelise) before trusting any comparison across this line.",
            file=sys.stderr,
        )
    return everything


def _closed_width_for(env: MoveCupEnv, height: float) -> float:
    """Returns the commanded grasp width a given grasp height implies [m, per jaw].

    Re-derived here rather than read from the config, because the config holds the width for the height it was built
    with. See the note in :func:`report_sweep` for why leaving it fixed invalidates a height comparison.

    Args:
        env: The environment, for its spawn mode.
        height: Grasp height above the cup's origin [m].

    Returns:
        The closed endpoint the task would command at that height.
    """
    from tasks.move_cup.assets import CupSpawnMode
    from tasks.move_cup.cfg import cup_contact_radius, cup_grasp_interference

    mode = CupSpawnMode(env.cfg.cup_spawn_mode)
    # Derived through the task's own functions rather than re-stated here: this is the number a *sweep* varies the height
    # against, so a second copy of the radius rule is a second answer to "what would the task command". The swept height
    # is the *grasp* height, which is the contact height for a side grasp and irrelevant to a top-down one, where the
    # pads land wherever the object is widest in their span.
    approach = str(getattr(env.cfg, "grasp_approach", "top"))
    if approach == "side":
        return float(cup_contact_radius(mode, "side", height) - cup_grasp_interference(mode, "side", height))
    return float(cup_contact_radius(mode, "top") - cup_grasp_interference(mode, "top"))


def _median(values: list[float]) -> float:
    """Returns the median of a non-empty list."""
    ordered = sorted(values)
    return ordered[len(ordered) // 2]
