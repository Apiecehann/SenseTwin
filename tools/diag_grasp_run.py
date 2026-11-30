"""Running the cycles: one fresh episode each, and the seed that pairs a repeat with the run it is compared against.

``run_cycle`` is the loop that steps the controller and fills a ``Cycle``, ``cycle_seed`` makes cycle ``i``'s layout a
function of ``(seed, i)`` alone, and ``run_cycles`` installs that seed before each reset. It sits beside the tool
because the tool's ``main`` keeps the sequence of its stages and calls each one.
"""

from __future__ import annotations

import torch
import warp as wp

from control.scripted import PickPlaceScriptedController
from tools.diag_grasp_cycle import (
    HOLD_PHASES,
    PALM_CONTACT_FORCE,
    REPORT_EVERY,
    Cycle,
    _Scene,
    hand_relative_slip,
    tilt_degrees,
)


def run_cycle(
    scene: _Scene, controller: PickPlaceScriptedController, *, verbose: bool = False, every: int = REPORT_EVERY
) -> Cycle:
    """Runs one full grasp cycle in a freshly reset episode.

    Args:
        scene: The resolved scene handles.
        controller: The scripted controller; it is reset, so repeats start from the first phase.
        verbose: Print a per-step line every ``every`` steps.
        every: Steps between per-step lines when ``verbose``.

    Returns:
        The cycle's measurements.
    """
    env = scene.env
    controller.reset()
    # A fresh episode. The reset also *records* the cycle that just ended, so that record is drained and dropped: it
    # describes an episode this function deliberately abandoned, not one that finished.
    env.reset()
    env.drain_episodes()

    target = scene.target_name
    start = scene.pose_row(target)[:3].clone()
    out = Cycle(start_xy=(float(start[0]), float(start[1])))
    # Read off the config and the controller rather than assumed: a sweep over grasp heights re-derives the press, and a
    # caller may have asked for a non-default close budget, so restating either here would report a denominator the
    # cycle did not run against.
    out.press_commanded = float(getattr(env.cfg, "grasp_press", 0.0))
    out.close_endpoint = float(env.cfg.gripper_closed_q)
    out.close_budget = next(phase.hold_steps for phase in controller.phases if phase.name == "close")

    phase: str | None = None
    best = 1e9
    steps_in_phase = 0
    # The slip's two anchors, both set on the close's last step: where the hand was and where the object was. See
    # `Cycle.slip` for why the object's own displacement is not the measurement.
    self_anchor: torch.Tensor | None = None
    cup_anchor: torch.Tensor | None = None
    for step in range(controller.total_steps):
        # Snapshot before the step, so the last pre-reset state is observable at all.
        previous = scene.pose_row(target)
        try:
            action = controller.act(env)
            env.step(action)
        except RuntimeError as exc:
            out.blown_up = str(exc).strip().splitlines()[0][:100]
            break
        records = env.drain_episodes()
        if records:
            record = records[0]
            out.ended_at = step
            out.terminal_cup = previous
            out.success = bool(record["success"])
            out.first_success_step = int(record["first_success_step"])
            break

        cup = scene.pose_row(target)
        current = scene.tool_position()
        out.cups_carried = max(out.cups_carried, float((cup[:3] - start).norm()))
        out.cup_lift = max(out.cup_lift, float(cup[2] - start[2]))
        assert controller._phase_goal is not None
        error = float(torch.linalg.norm(controller._phase_goal - current, dim=-1)[0])
        magnitude = torch.linalg.norm(wp.to_torch(scene.forces), dim=-1)[0]
        out.peak_force = max(out.peak_force, float(magnitude.max()))
        # The palm, on **every** step — and this used to be inside the `close` branch below, which is the one phase in
        # which the palm cannot touch anything: the hand is still above the cup, and the pads have not closed yet. The
        # channel exists for a *carry* failure, a question the close cannot answer, so sampling it only during the close
        # made this tool print "palm contact in 0/16 cycles, peak 0.0 N" for sixteen cycles in which the palm reads tens
        # of newtons on the way to the goal, and that channel later had to be measured with its own probe to find out. A
        # statistic taken over a window where the quantity is zero by construction is a measurement of the window. The
        # jaw forces stay close-only: they are the close's own criterion, and that is what they are for.
        palm = float(env.hand_forces()[0, 0])
        out.palm_force = max(out.palm_force, palm)
        if out.first_palm_step is None and palm > PALM_CONTACT_FORCE:
            out.first_palm_step = step
        if controller.last_phase == "close":
            # The close's own stopping criterion, sampled from the *controller's* signal rather than re-derived, so this
            # cannot disagree with the decision the controller actually made. What it separates is "the jaws never reached
            # the force" from "they reached it and the criterion still did not fire".
            jaw = env.jaw_forces()[0]
            width = float(scene.robot.data.joint_pos.torch[0, scene.finger_ids].mean())
            out.close_width = width
            if out.touch_width is None and bool((jaw > 0.05).any()):
                out.touch_width = width
            peaks = (float(jaw[0]), float(jaw[1])) if jaw.numel() >= 2 else (float(jaw[0]), float(jaw[0]))
            out.close_force = (
                peaks if out.close_force is None else tuple(max(a, b) for a, b in zip(out.close_force, peaks))
            )
            out.close_loaded_steps = max(out.close_loaded_steps, int(controller._grasp_steps.max()))
            out.grasped = out.grasped or bool(controller._grasped.any())
        # Pacing, on every phase. `close_steps` and `close_command` are the two numbers that decide whether the close
        # ended on its force criterion or merely ran out of steps: the commanded width is the controller's own ramp, and it
        # is clamped at the endpoint, so reading it against `gripper_closed_q` attributes the shortfall.
        lean = tilt_degrees(cup)
        out.phase_tilt[controller.last_phase] = max(out.phase_tilt.get(controller.last_phase, 0.0), lean)
        if lean > out.max_tilt:
            out.max_tilt, out.max_tilt_phase = lean, controller.last_phase
        if controller.last_phase == "close":
            out.close_steps += 1
            out.close_command = float(controller._gripper_width[0])
            out.tilt_close = lean
            out.finger_close_end = float(scene.robot.data.joint_pos.torch[0, scene.finger_ids].mean())
            # The reference for the slip: where the *hand* and the object both were when the close ended. The object's
            # own displacement cannot distinguish a carry from a slip, because the tool is moving too.
            self_anchor = current[0, :2].clone()
            cup_anchor = cup[:2].clone()
        elif controller.last_phase == "lift" and out.lift_first_tilt is None:
            # The step the load goes one-sided. The forces are read *after* the step, not from the controller's own read:
            # the controller samples the sensor while it is composing the action, so its `_jaw_forces` on the first lift
            # step is the state the close *left behind* — 3.1/3.1 N on the measured cycle whose post-step forces are
            # 0.0/43.8 N. Reading it the controller's way would put the one-sided load one step later than it happens.
            out.lift_first_tilt = lean
            forces = env.jaw_forces()[0]
            out.lift_first_jaws = (float(forces[0]), float(forces[1]))
        if controller.last_phase in HOLD_PHASES and cup_anchor is not None and self_anchor is not None:
            # What the grip failed to hold: the object's motion *relative to the hand*, in the plane.
            relative = hand_relative_slip(cup[:2], cup_anchor, current[0, :2], self_anchor)
            out.slip = max(out.slip, relative)
            if controller.last_phase == "lift":
                out.slip_lift = relative
                out.tilt_lift_end = lean
                out.finger_lift_end = float(scene.robot.data.joint_pos.torch[0, scene.finger_ids].mean())
        if controller.last_phase != phase:
            if phase is not None:
                out.phases.append((phase, best, steps_in_phase))
            phase = controller.last_phase
            best, steps_in_phase = error, 0
        steps_in_phase += 1
        best = min(best, error)
        if verbose and step % max(every, 1) == 0:
            # The hand's own height, because the jaw sensor cannot see a palm collision: the tool point is the finger
            # *origins*, so a target that puts them level with the cup's top also puts the palm level with its rim, and
            # a few millimetres of overshoot is a collision the jaw force reports as 0.0 N. The palm's *force* is on the
            # same line for the same reason — it is the channel that separates "the pads missed" from "the hand is on
            # the cup", and leaving it out of the per-step trace meant reading a palm collision out of the jaw zeros.
            hand_z = float(scene.robot.data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0, scene.hand_ids[0], 2])
            palm = float(env.hand_forces()[0, 0])
            # The cup's uprightness, on the same line as its height, because a cup's *origin* drops for two different
            # reasons and only one of them is sinking: a leaning cup's base centre stays put while its origin falls, and
            # a buried one's does not. Without this the two are the same number (``cup_z``).
            upright = 1.0 - 2.0 * (float(cup[3]) ** 2 + float(cup[4]) ** 2)
            # The object's *axis* at the tool's own height, next to the offset against its base centre. A cup's pose is
            # its base, so for a leaning cup the two are different points, and by the amount that decides a side grip:
            # a 2.6 degree lean displaces the axis by 2 mm at a 45 mm grasp height, against a wall-capped press of
            # 0.78 mm per side. Without this column a systematic aim error and a servo droop are the same number.
            qw, qx, qy, qz = (float(v) for v in cup[3:7])
            axis_x = 2.0 * (qx * qz + qw * qy)
            axis_y = 2.0 * (qy * qz - qw * qx)
            axis_z = 1.0 - 2.0 * (qx * qx + qy * qy)
            along = (float(current[0, 2]) - float(cup[2])) / axis_z if abs(axis_z) > 1e-6 else 0.0
            axis_off = [
                float(current[0, 0]) - (float(cup[0]) + axis_x * along),
                float(current[0, 1]) - (float(cup[1]) + axis_y * along),
            ]
            # The *commanded* width beside the fingers' own: the close ramps its own endpoint, so when the press comes
            # up short the question is always whether the ramp finished. `cmd` equal to `closed_q` (28.0 mm on the cube)
            # says it did and the shortfall is the servo's, above it says the ramp ran out of steps.
            command = "-" if controller._gripper_width is None else f"{float(controller._gripper_width[0]) * 1000:6.2f}"
            print(
                f"    s{step:3d} {controller.last_phase:<9} err={error * 1000:7.2f}mm "
                f"aim={controller.last_approach_error * 1000:6.1f}mrad "
                f"tool_z={float(current[0, 2]):.4f} hand_z={hand_z:.4f} cup_z={float(cup[2]):.4f} "
                f"tilt={lean:5.1f}deg up={upright:+.3f} cup={[round(float(v), 4) for v in cup[:3]]} "
                f"offset={[round(float(v), 4) for v in (current[0, :2] - cup[:2])]} "
                f"axis_off={[round(v, 4) for v in axis_off]} "
                f"fingers={[round(float(v), 4) for v in scene.robot.data.joint_pos.torch[0, scene.finger_ids]]} "
                f"cmd={command} |F|={[round(float(v), 1) for v in magnitude]} palm={palm:.1f}"
            )
    if phase is not None:
        out.phases.append((phase, best, steps_in_phase))
    out.completed = out.ended_at is None and controller.finished
    if out.ended_at is None:
        # Nothing reset, so the task's own predicate is still readable on the live state. Taking the verdict from the
        # episode record alone would under-report: success *terminates* the episode, but a predicate satisfied in the
        # last few steps may not have finished its hold latch before the script ran out of phases.
        out.success = bool(env.evaluate_task().per_env_success[0])
    return out


def cycle_seed(seed: int, index: int) -> int:
    """Returns the torch seed for cycle ``index`` of a run whose ``--seed`` is ``seed``.

    **Why per cycle, and not once at the top.** This tool used to call ``torch.manual_seed`` once, before the environment
    was built, and take each cycle's layout from wherever the stream had got to. That is *not* reproducible, because the
    environment draws from the same stream whenever an episode ends: a cycle that terminates early triggers a reset,
    which samples a layout, so a run with two abandoned episodes consumes the sequence differently from a run with none
    — and the two then sample **different layouts for the same cycle index**. Measured on three 16-cycle runs of
    ``--cup-spawn-mode cube --repeat 16 --noise 0.030`` (seed 7): only cycle 0 shared a layout, and each run drew a
    different subset of the pool. Every cross-run rate comparison taken that way — including the "8 of 16 sampled"
    figure — was comparing different layout sets, which is the confound this function removes.

    Re-seeding before each reset makes cycle ``i``'s layout a function of ``(seed, i)`` and nothing else. The seeds stay
    distinct, so a sample still covers the reset distribution; the *sequence* becomes fixed, so two runs of two
    configurations are paired cycle by cycle and a difference between them is a difference and not a different draw.

    Args:
        seed: The run's ``--seed``.
        index: Zero-based cycle index.

    Returns:
        The seed to install before that cycle's reset.
    """
    return int(seed) + int(index)


def run_cycles(
    scene: _Scene,
    controller: PickPlaceScriptedController,
    count: int,
    seed: int,
    *,
    verbose: bool = False,
    every: int = REPORT_EVERY,
) -> list[Cycle]:
    """Runs ``count`` cycles, pinning each one's layout to its own seed.

    Args:
        scene: The resolved scene handles.
        controller: The scripted controller.
        count: Cycles to run.
        seed: The run's ``--seed``; see :func:`cycle_seed`.
        verbose: Print a per-step trace.
        every: Steps between traced lines when ``verbose``.

    Returns:
        The cycles, in run order.
    """
    cycles = []
    for index in range(count):
        # Installed here rather than inside ``run_cycle`` because the layout is sampled by the reset that function opens
        # with, and this is the last moment before it.
        torch.manual_seed(cycle_seed(seed, index))
        cycles.append(run_cycle(scene, controller, verbose=verbose, every=every))
    return cycles
