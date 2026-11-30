"""What a cycle and a distribution print.

``report_cycle`` prints one cycle against the tolerances it declares, ``_report_close`` the close against the criterion
it was supposed to stop on, and ``report_distribution`` the outcome distribution over several cycles. The last two are
separate because a sweep of grasp heights cannot address a close that never reached its force.
"""

from __future__ import annotations

import sys

import torch

from control.scripted import APPROACH_PHASES, GRIPPER_GRASP_FORCE
from tasks.move_cup.env import MoveCupEnv
from tools.diag_grasp_cycle import PALM_CONTACT_FORCE, Cycle, _Scene


def report_cycle(env: MoveCupEnv, scene: _Scene, cycle: Cycle) -> bool:
    """Prints the detail of one cycle and returns whether the task's predicate holds.

    Args:
        env: The environment.
        scene: The resolved scene handles.
        cycle: The cycle to report.

    Returns:
        Whether the task's success predicate is satisfied.
    """
    print(f"{'phase':<10} {'best':>10} {'steps':>6} {'tolerance':>10}")
    # The approach's *own* phase sequence, not `PHASES`: a side grasp runs an `orient` phase the top-down one does not,
    # and looking its spec up in the top-down table raised `StopIteration` on every side cycle this tool reported.
    specs = {phase.name: phase for phase in APPROACH_PHASES[str(env.cfg.grasp_approach)]}
    for name, error, steps in cycle.phases:
        spec = specs[name]
        flag = "OK" if error <= spec.tolerance else "MISS"
        print(f"{name:<10} {error * 1000:8.2f}mm {steps:6d} {spec.tolerance * 1000:8.1f}mm {flag}")

    target = scene.pose_row(scene.target_name)
    reference = scene.pose_row(scene.reference_name)
    goal = torch.stack([reference[0], reference[1] + env.side_sign[0] * env.cfg.goal_gap, reference[2]])
    upright = 1.0 - 2.0 * (float(target[3]) ** 2 + float(target[4]) ** 2)
    fingers = scene.robot.data.joint_pos.torch[0, scene.finger_ids]
    span = float(env.cfg.gripper_open_q) - float(env.cfg.gripper_closed_q)
    open_ratio = float((fingers.mean() - float(env.cfg.gripper_closed_q)) / span)

    print(f"\n  cup vs goal      |d| = {float((target[:3] - goal).norm()) * 1000:7.1f} mm "
          f"(x tol {env.cfg.success_x_tolerance * 1000:.0f}, z tol {env.cfg.success_table_height_tolerance * 1000:.0f})")
    print(f"  side gap         {float((target[1] - reference[1]) * env.side_sign[0]):+.4f} m "
          f"(min {env.cfg.success_min_side_gap})")
    print(f"  upright          {upright:+.3f} (min {env.cfg.success_upright_threshold})")
    print(f"  gripper open     {open_ratio:.2f} (min {env.cfg.success_gripper_open_ratio})")
    print(f"  peak jaw contact {cycle.peak_force:.1f} N")
    print(f"  cup carried      {cycle.cups_carried * 1000:.1f} mm, lifted {cycle.cup_lift * 1000:.1f} mm")
    print(f"  lean             {cycle.max_tilt:.1f}deg max, in {cycle.max_tilt_phase}; "
          f"{cycle.tilt_close:.1f}deg at the close's last step, {cycle.tilt_lift_end:.1f}deg at the lift's end")
    print(f"  slip in the grip {cycle.slip * 1000:.2f} mm worst, {cycle.slip_lift * 1000:.2f} mm by the end of the "
          f"lift - hand-relative, so this is what the grip did not hold")
    if cycle.finger_close_end is not None and cycle.finger_lift_end is not None:
        print(f"  fingers          {cycle.finger_close_end * 1000:.2f} mm at the close's end, "
              f"{cycle.finger_lift_end * 1000:.2f} mm at the lift's end "
              f"({(cycle.finger_lift_end - cycle.finger_close_end) * 1000:+.2f} mm through the lift)")
    if cycle.lift_first_tilt is not None:
        jaws = "-" if cycle.lift_first_jaws is None else [round(v, 1) for v in cycle.lift_first_jaws]
        print(f"  first lift step  {cycle.lift_first_tilt:.1f}deg lean, jaws {jaws} N "
              f"- the step the load goes one-sided")
    if cycle.phase_tilt:
        print(f"  lean by phase    " + ", ".join(f"{name} {value:.1f}" for name, value in cycle.phase_tilt.items()))
    _report_close(env, cycle)

    if cycle.ended_at is not None:
        assert cycle.terminal_cup is not None
        position = [round(float(v), 4) for v in cycle.terminal_cup[:3]]
        print(f"  episode ended    step {cycle.ended_at}: the metrics above are measured after a reset")
        print(f"  last pre-reset   cup at {position} — this is the state the cycle actually produced;")
        print("                   everything above it belongs to a fresh episode")
    else:
        print("  episode ended    none — the pose above is the live end-of-run pose")

    if cycle.ended_at is not None:
        print(
            "\nNOT YET: the episode ended before the cycle completed, so the success predicate cannot be evaluated on "
            "the state that produced it (the environment already respawned the cup).",
            file=sys.stderr,
        )
        return False
    result = env.evaluate_task()
    print(f"\n  first_success_step = {int(env._first_success_torch[0].item())}")
    print(f"  task verdict       = {result.outcomes[0]}")
    return bool(result.per_env_success[0])


def _report_close(env: MoveCupEnv, cycle: Cycle) -> None:
    """Prints what the close actually did, against the criterion it was supposed to stop on.

    This is the one place the distinction between the *physics* and the *signal* is visible. The close is a
    force-limited ramp: it slows when a jaw reports contact and stops when **both** jaws have held
    :data:`~control.scripted.GRIPPER_GRASP_FORCE` for several consecutive steps. So a cycle that presses millimetres past
    first contact and still reports one jaw at a few newtons is not a failed grasp, it is a failed *measurement* — and a
    sweep of grasp heights cannot fix it, which is why the two are worth separating before any sweep is read.

    Args:
        env: The environment.
        cycle: The cycle to report.
    """
    closed = float(env.cfg.gripper_closed_q)
    if cycle.close_width is None or cycle.close_force is None:
        print(f"  close            never reached (commanded width {closed * 1000:.2f} mm)")
        return
    touch = "-" if cycle.touch_width is None else f"{cycle.touch_width * 1000:.2f} mm"
    pressed = "-" if cycle.touch_width is None else f"{(cycle.touch_width - cycle.close_width) * 1000:+.2f} mm"
    print(f"  close width      fingers ended at {cycle.close_width * 1000:.2f} mm, endpoint "
          f"{closed * 1000:.2f} mm ({1e3 * (cycle.close_width - closed):+.2f} mm above it)")
    # The ramp's own endpoint beside the fingers' position. These two lines are the whole attribution: the ramp is the
    # controller's commanded width and it clamps at `closed`, so a `pacing` line at the endpoint with a shortfall above it
    # is the *servo* stalling against the contact, and a `pacing` line short of the endpoint is the budget.
    command = "-" if cycle.close_command is None else f"{cycle.close_command * 1000:.2f} mm"
    endpoint = "-" if cycle.close_command is None else (
        "reached" if cycle.close_command <= closed + 1e-9 else f"{1e3 * (cycle.close_command - closed):.2f} mm short"
    )
    print(f"  pacing           {cycle.close_steps} step(s) of budget; ramp at {command} -> endpoint {endpoint}")
    print(f"  touched at       {touch}; pressed {pressed} past first contact")
    print(f"  jaw peaks        {[round(v, 1) for v in cycle.close_force]} N against a {GRIPPER_GRASP_FORCE:.0f} N "
          f"criterion; loaded together for at most {cycle.close_loaded_steps} consecutive step(s)")
    where = "-" if cycle.first_palm_step is None else f"first at step {cycle.first_palm_step}"
    print(f"  palm peak        {cycle.palm_force:.2f} N ({where}) - a jaw-only sensor cannot see this channel")
    if not cycle.grasped:
        weakest, strongest = min(cycle.close_force), max(cycle.close_force)
        if cycle.palm_force > PALM_CONTACT_FORCE and strongest <= 0.05:
            reason = (f"the HAND is against the object ({cycle.palm_force:.1f} N) while both jaws read zero - this is "
                      f"a palm collision, not a failed close, and no jaw-height sweep can fix it")
        elif strongest <= 0.05:
            reason = "no jaw and no palm reported touching the object at all"
        else:
            reason = "the jaws found the object but the criterion never held, so the close ended on its step budget"
        print(f"  grasp criterion  NEVER MET - jaw peaks {weakest:.1f}/{strongest:.1f} N against "
              f"{GRIPPER_GRASP_FORCE:.0f} N each; {reason}")


def report_distribution(cycles: list[Cycle], noise: float | None) -> bool:
    """Prints the outcome distribution over several cycles and returns whether every one succeeded.

    Args:
        cycles: The cycles, in run order.
        noise: The layout noise in force [m], or ``None`` for the deterministic play layout.

    Returns:
        Whether every cycle satisfied the task's predicate.
    """
    layout = "deterministic" if not noise else f"xy noise +/-{noise:.3f} m"
    carried = sorted(cycle.cups_carried for cycle in cycles)
    lifts = sorted(cycle.cup_lift for cycle in cycles)
    print(f"\n{'#':>3} {'outcome':<12} {'ended':>6} {'carried':>9} {'lifted':>8} {'peak F':>8}"
          f" {'pressed':>9} {'jaw0':>7} {'jaw1':>7} {'palm':>7} {'grasp':>6} {'cstep':>6} {'cmd':>7}"
          f" {'tilt1':>7} {'tiltmax':>8} {'cup xy [mm]':>16}")
    for index, cycle in enumerate(cycles):
        if cycle.success:
            outcome = "SUCCESS"
        elif cycle.blown_up is not None:
            # Reported as its own outcome rather than left to look like "the arm never touched the cup": an abandoned
            # cycle has *all-zero* metrics by construction, and 14 of 16 side cycles once reported exactly that while
            # the real cause was a singular solve the table did not show.
            outcome = "ABANDONED"
        elif cycle.ended_at is not None:
            outcome = "dropped"
        else:
            # ``ended_at is None`` states one thing: the episode never ended, so the object was not placed. It does
            # **not** state that the object was never grasped, and calling it "no grasp" did. On the cube at 600 Hz,
            # five of seven such cycles carried the cube 258-326 mm — the same distance the successes carried it — so
            # the column was reporting a placement failure as a grasping one, and the contradiction was only visible by
            # reading it against the ``carried`` column beside it. The metrics that separate the two are those columns,
            # not this label.
            outcome = "unplaced"
        ended = "-" if cycle.ended_at is None else str(cycle.ended_at)
        # The close's own numbers, per cycle: how far it pressed past first contact, what *each* jaw reached against the
        # criterion, and whether the criterion fired. Without these, "the cycle did not succeed" conflates a close that
        # never touched the
        # object with one that touched it and was stopped by its step budget. Both jaws are printed separately because
        # the failure this scene actually produces is one-sided - 121 N on one jaw and 0.0 N on the other reads as a
        # single 0.0 if only the weaker one is shown.
        pressed = "-" if cycle.touch_width is None or cycle.close_width is None else (
            f"{(cycle.touch_width - cycle.close_width) * 1000:+.2f}"
        )
        jaws = ("-", "-") if cycle.close_force is None else tuple(f"{value:.1f}" for value in cycle.close_force)
        layout = "-" if cycle.start_xy is None else f"{cycle.start_xy[0] * 1000:.1f},{cycle.start_xy[1] * 1000:.1f}"
        # `cmd` beside `pressed` is what makes this table readable as an attribution rather than a result: the ramp's
        # commanded width is clamped at the endpoint, so at the endpoint the press was limited by the servo and short of
        # it by the budget. `tilt1` is the lean on the *first* lift step, which is the step the one-sided load appears
        # on, and `tiltmax` is the peak over the whole cycle.
        command = "-" if cycle.close_command is None else f"{cycle.close_command * 1000:.2f}"
        tilt1 = "-" if cycle.lift_first_tilt is None else f"{cycle.lift_first_tilt:.1f}"
        print(
            f"{index:>3} {outcome:<12} {ended:>6} {cycle.cups_carried * 1000:8.1f}mm "
            f"{cycle.cup_lift * 1000:7.1f}mm {cycle.peak_force:7.1f}N {pressed:>9} {jaws[0]:>7} {jaws[1]:>7} "
            f"{cycle.palm_force:7.1f} {('yes' if cycle.grasped else 'NO'):>6} {cycle.close_steps:>6} {command:>7} "
            f"{tilt1:>7} {cycle.max_tilt:7.1f}d {layout:>16}"
        )

    successes = sum(cycle.success for cycle in cycles)
    print(f"\n  {successes}/{len(cycles)} succeeded over {layout}")
    abandoned = [cycle for cycle in cycles if cycle.blown_up is not None]
    if abandoned:
        print(f"  ABANDONED in {len(abandoned)}/{len(cycles)} cycles (their metrics are all zero by construction):")
        for cycle in abandoned[:4]:
            print(f"    {cycle.blown_up}")
    print(f"  cup carried: median {carried[len(carried) // 2] * 1000:.1f} mm, best {carried[-1] * 1000:.1f} mm")
    print(f"  cup lifted:  median {lifts[len(lifts) // 2] * 1000:.1f} mm, best {lifts[-1] * 1000:.1f} mm")
    grasped = sum(cycle.grasped for cycle in cycles)
    print(f"  close criterion met in {grasped}/{len(cycles)} cycles "
          f"(both jaws at {GRIPPER_GRASP_FORCE:.0f} N, sustained)")
    palms = sum(1 for cycle in cycles if cycle.palm_force > PALM_CONTACT_FORCE)
    print(f"  palm contact in {palms}/{len(cycles)} cycles, peak {max(cycle.palm_force for cycle in cycles):.1f} N "
          f"- the channel the jaw sensors cannot see")
    # The attribution, aggregated. `at_endpoint` is the number of cycles whose *commanded* width reached the closed
    # endpoint: those are the ones where the budget was not what stopped the press, and separating them from the rest is
    # what makes a "the press is short" reading actionable.
    pressed_values = [
        (cycle.touch_width - cycle.close_width)
        for cycle in cycles
        if cycle.touch_width is not None and cycle.close_width is not None
    ]
    if pressed_values:
        ordered = sorted(pressed_values)
        print(f"  press achieved  median {ordered[len(ordered) // 2] * 1000:.2f} mm, "
              f"range {ordered[0] * 1000:.2f}-{ordered[-1] * 1000:.2f} mm "
              f"of the {cycles[0].press_commanded * 1000:.2f} mm this object is commanded")
    commands = [cycle.close_command for cycle in cycles if cycle.close_command is not None]
    if commands:
        endpoint = sum(1 for value in commands if value <= cycles[0].close_endpoint + 1e-9)
        print(f"  close ramp      reached the closed endpoint in {endpoint}/{len(commands)} cycles; "
              f"budget used at most {max(cycle.close_steps for cycle in cycles)} of {cycles[0].close_budget} steps")
    tilts = [cycle.lift_first_tilt for cycle in cycles if cycle.lift_first_tilt is not None]
    if tilts:
        ordered = sorted(tilts)
        print(f"  lean at liftoff median {ordered[len(ordered) // 2]:.1f}deg, "
              f"range {ordered[0]:.1f}-{ordered[-1]:.1f}deg")
    peaks = sorted(cycle.max_tilt for cycle in cycles)
    print(f"  lean peak       median {peaks[len(peaks) // 2]:.1f}deg, worst {peaks[-1]:.1f}deg")
    slips = sorted(cycle.slip for cycle in cycles)
    print(f"  slip in the grip median {slips[len(slips) // 2] * 1000:.2f} mm, worst {slips[-1] * 1000:.2f} mm "
          f"- hand-relative lateral displacement, so a carry would be ~0")
    lift_slips = sorted(cycle.slip_lift for cycle in cycles)
    print(f"  slip by liftoff  median {lift_slips[len(lift_slips) // 2] * 1000:.2f} mm, worst "
          f"{lift_slips[-1] * 1000:.2f} mm")
    travels = [
        cycle.finger_lift_end - cycle.finger_close_end
        for cycle in cycles
        if cycle.finger_lift_end is not None and cycle.finger_close_end is not None
    ]
    if travels:
        ordered = sorted(travels)
        closing = sum(1 for value in travels if value < 0.0)
        print(f"  fingers in lift  median {ordered[len(ordered) // 2] * 1000:+.2f} mm; still closing in "
              f"{closing}/{len(travels)} cycles")
    return successes == len(cycles)
