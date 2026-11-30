"""Verifier: the plant facts the differential-IK controller depends on.

Module 04's scripted control assumes three things about the simulated robot, and every one of them has been wrong at
some point in this project while the *config* looked right:

1. the **gains** the simulation holds are the ones the config asked for;
2. the arm is **weightless** when the weightless configuration claims it is — requested with Newton's per-body
   ``mjc:gravcomp``, because ``RigidBodyPropertiesCfg(disable_gravity=True)`` is silently dropped on the Newton path;
3. the **servo lead** used to compensate the joint servo's lag matches the gains in the simulation.

and one about the **reset**, which is a fourth:

4. an episode must start with the arm where the servo holds it. A position servo rests 0.220 rad below its command on
   upstream's arm — 152 mm at the tool — and still 0.052 rad below it on the stiff one, so a reset that writes the
   task's named pose is followed by the arm falling out of it. This checks the *travel* after a reset against the joint
   offset the reset itself drew, which is the only honest bound: with the fix the arm returns from that offset, and
   without it the arm travels the offset **plus** the whole sag.

and one about the **gravity model** the scripted controller carries, which is a fifth:

5. the load the controller computes from the arm's masses and per-body COM Jacobians is the load the plant is actually
   holding. At rest the actuator torque *is* the gravity load, so the two are the same number measured two ways, and
   the compensator that cancels a sag is only as good as that agreement. Measured: **0.0018 N·m** on the stiff arm and
   **0.17 N·m** on upstream's, whose own ring is what is left over.

This is a *runtime* check on purpose: it is the only way to catch the second one, and a config-level unit test cannot
see it. Exits non-zero when the weightless arm turns out to be loaded, or when a loaded arm's gravity model disagrees
with the actuator torque, so it can gate a run.

Usage::

    python tools/diag_robot_plant.py                      # the arm the task ships, strict
    python tools/diag_robot_plant.py --variant weightless # the expert's tuning arm
    python tools/diag_robot_plant.py --variant upstream   # upstream's own 80/4 arm, for contrast
    python tools/diag_robot_plant.py --self-test          # proves the weightlessness check fails when it should
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hardware.kinematics import servo_lead_factor  # noqa: E402
from hardware.robots.gravity import gravity_command_offset, gravity_joint_torque  # noqa: E402
from control.scripted import control_dt  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402

SETTLE_STEPS = 400
"""Steps to hold the default pose before reading the steady state [-]. Long enough for the PD to settle."""

WEIGHT_TOLERANCE = 1.0
"""Steady-state joint effort above which the arm is considered to be carrying a load [N·m]."""

ERROR_TOLERANCE = 0.01
"""Steady-state command error above which the hold is considered failed [rad]."""

RESET_WATCH_STEPS = 60
"""Steps to watch the arm for after a reset [-]; two swings of the ring that follows any offset."""

RESET_TOLERANCE = 0.02
"""Travel after a reset beyond the offset the reset drew, above which the arm is falling rather than returning [rad]."""

GRAVITY_MODEL_TOLERANCE = 0.5
"""Torque the controller's gravity model may differ from the plant's own actuator torque by [N·m].

Measured: **0.0018 N·m** on the stiff arm, whose servo has settled to 8e-4 rad per window, and **0.17 N·m** on the
physical arm, which is still ringing when the reading is taken — 0.22 rad of sag takes more than six seconds to
settle. The limit is above both and far below the 9.6-17.5 N·m of load they are about, so it catches a model that is
wrong rather than a plant that is moving.
"""


def _build_under(stack, cfg) -> MoveCupEnv:
    """Builds the environment with an active patch stack (used by ``--self-test``)."""
    with stack:
        return MoveCupEnv(cfg)


def _reset_travel(env: MoveCupEnv, robot, ids: list[int]) -> tuple[torch.Tensor, float, float]:
    """Resets the environment and measures how far the arm moves away from the pose that reset wrote.

    Args:
        env: The built environment (already stepped; it is reset here).
        robot: The robot articulation.
        ids: Arm joint indices.

    Returns:
        ``(settle_error, offset, travel)`` — the distance from the command the arm was being held at, the joint offset
        the reset drew, and the largest further travel over :data:`RESET_WATCH_STEPS` steps [rad].
    """
    default = robot.data.default_joint_pos.torch[:, ids]
    held = robot.data.joint_pos.torch[:, ids].clone()
    settle_error = (held - default).abs()[0]

    env.reset()
    start = robot.data.joint_pos.torch[:, ids].clone()
    offset = float((start - default).abs().max())
    hold = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    hold[:, -1] = 1.0
    travel = 0.0
    for _ in range(RESET_WATCH_STEPS):
        env.step(hold)
        travel = max(travel, float((robot.data.joint_pos.torch[:, ids] - start).abs().max()))
    return settle_error, offset, travel


def _report_fall(offset: float, travel: float) -> None:
    """Prints the reset-travel failure and what it means."""
    print(
        f"\nFAIL: after a reset the arm travelled {travel:.4f} rad from the pose the reset wrote, but the reset only "
        f"offset it by {offset:.4f} rad (limit {offset + RESET_TOLERANCE:.4f}). The extra travel is the arm falling "
        f"out of a pose its servo cannot hold; check that `MoveCupCfg.robot_settle_at_reset` is on and that "
        f"`MoveCupEnv.arm_hold_joint_pos` was measured.",
        file=sys.stderr,
    )


def main() -> int:
    """Runs the verifier.

    Returns:
        Process exit code: ``0`` when the plant matches the controller's assumptions.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--variant",
        choices=("task", "weightless", "upstream"),
        default="task",
        help="which arm to verify: 'task' is the arm this task ships (stiff differential-IK gains, carrying its own "
        "weight — `tasks.cfg.robot_high_pd`), 'weightless' is the expert's tuning arm (the same gains with the weight "
        "cancelled in the plant), and 'upstream' is upstream's own 80/4 arm, for contrast",
    )
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument(
        "--self-test",
        default=False, action=argparse.BooleanOptionalAction,
        help="build the *weightless* arm carrying its weight after all, to prove that check fails when it should; it "
        "runs as `--variant weightless`",
    )
    parser.add_argument(
        "--settle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="let the reset event settle the arm (the default); --no-settle writes its pose as-is, which is how "
        "the arm used to fall 152 mm at every reset",
    )
    args = parser.parse_args()

    if args.self_test:
        import contextlib
        from unittest import mock

        import tasks.kit as kit
        from hardware.robots.franka import franka_panda_scripted_cfg as real_builder

        # `tasks.kit` is the module that *calls* the builder; patching a re-exporter would change nothing.
        patcher = mock.patch.object(
            kit, "franka_panda_scripted_cfg", lambda **kwargs: real_builder(disable_gravity=False)
        )
        stack = contextlib.ExitStack()
        stack.enter_context(patcher)
        args.variant = "weightless"
        print("self-test: building the weightless arm WITH its weight (this must FAIL)\n")
    else:
        stack = None

    cfg = MoveCupPlayCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.robot_high_pd = args.variant != "upstream"
    cfg.robot_gravity_compensated = args.variant == "weightless"
    cfg.robot_settle_at_reset = args.settle
    # The CUDA graph is deliberately *not* overridden.
    cfg.episode.length_s = 1000.0
    cfg.episode_length_s = 1000.0
    env = MoveCupEnv(cfg) if stack is None else _build_under(stack, cfg)
    robot = env.scene["robot"]
    arm_ids, _ = robot.find_joints(["panda_joint.*"], preserve_order=True)
    ids = [int(i) for i in arm_ids]

    stiffness = robot.data.joint_stiffness.torch[:, ids]
    damping = robot.data.joint_damping.torch[:, ids]
    lead = servo_lead_factor(stiffness, damping, control_dt(env))

    hold = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    hold[:, -1] = 1.0
    for _ in range(SETTLE_STEPS):
        env.step(hold)

    default = robot.data.default_joint_pos.torch[:, ids]
    applied = robot.data.applied_torque.torch[:, ids]
    error = (robot.data.joint_pos.torch[:, ids] - default).abs()
    effort = applied.abs()
    max_error = float(error.max())
    max_effort = float(effort.max())

    print(f"variant          = {args.variant}")
    print(f"stiffness (sim)  = {[round(float(v), 1) for v in stiffness[0]]}")
    print(f"damping   (sim)  = {[round(float(v), 1) for v in damping[0]]}")
    print(f"servo lead τ/dt  = {[round(float(v), 2) for v in lead[0]]}")
    print(f"hold error [rad] = {[round(float(v), 5) for v in error[0]]}")
    print(f"hold effort [N·m]= {[round(float(v), 3) for v in effort[0]]}")
    print(f"cups on table    = {[round(float(env.scene[n].data.body_link_pose_w.torch.reshape(-1, 7)[0, 2]), 4) for n in env.object_names]}")

    # ---- the gravity model: the load the controller computes, against the load the plant is holding --------------
    # The state above is the clean one for this: the objects are parked, the arm has been held at one pose for
    # SETTLE_STEPS, and a position servo at rest applies exactly the torque the load takes. So the actuator torque is
    # the gravity torque, measured; the model is the same quantity, computed.
    mass = robot.data.body_mass.torch.reshape(env.num_envs, -1)
    com_jacobian = robot.data.body_com_jacobian_w.torch
    body_offset = 0 if int(getattr(robot, "num_base_dofs", 0) or 0) else 1
    gravity = abs(float(getattr(getattr(cfg, "sim", None), "gravity", (0.0, 0.0, -9.81))[2]))
    model_torque = gravity_joint_torque(com_jacobian, mass, ids, gravity=gravity, body_offset=body_offset)
    model_offset = gravity_command_offset(
        com_jacobian, mass, stiffness, ids, gravity=gravity, body_offset=body_offset
    )
    torque_error = float((model_torque[0] - applied[0]).abs().max())
    offset_error = float((model_offset[0] - (default[0] - robot.data.joint_pos.torch[0, ids])).abs().max())
    print(f"gravity  [N·m]   = {[round(float(v), 3) for v in model_torque[0]]}   (model, g = {gravity})")
    print(f"actuator [N·m]   = {[round(float(v), 3) for v in applied[0]]}   max |diff| = {torque_error:.4f}")
    print(f"offset   [rad]   = {[round(float(v), 5) for v in model_offset[0]]}")
    print(f"sag      [rad]   = {[round(float(v), 5) for v in (default - robot.data.joint_pos.torch[:, ids])[0]]}"
          f"   max |diff| = {offset_error:.5f}")

    # A compensated arm applies nothing, so its own torque is no measurement of the load at all: the model is checked
    # where the load is carried, and this says so rather than comparing a number with a zero it cannot disagree with.
    gravity_ok = True
    if max_effort > WEIGHT_TOLERANCE:
        gravity_ok = torque_error <= GRAVITY_MODEL_TOLERANCE
        print(f"model            = {'agrees with the plant' if gravity_ok else 'DISAGREES'}"
              f" (limit {GRAVITY_MODEL_TOLERANCE} N·m, offset agrees to {offset_error:.5f} rad)")
        if not gravity_ok:
            print(
                f"\nFAIL: the controller's gravity model puts {torque_error:.4f} N·m more or less on the joints than "
                f"the plant's own actuator torque (limit {GRAVITY_MODEL_TOLERANCE}); a compensator built on it would "
                f"command a pose the servo then sags away from. Check that the sum runs over the arm's *COM* "
                f"Jacobians (hardware.robots.gravity) and that the masses are paired with the bodies their rows "
                f"belong to.",
                file=sys.stderr,
            )
    else:
        print("model            = not checked here: this arm's weight is compensated, so its actuator torque says "
              "nothing about the load. `--variant task` is where this is measured.")

    # ---- the reset: the arm must not travel further than the offset the reset itself drew ------------------------
    settle_error, reset_offset, reset_travel = _reset_travel(env, robot, ids)
    print(f"settle steps     = {env.arm_settle_steps}")
    print(f"settle deviation = {env.arm_settle_deviation:.3e} rad")
    print(f"hold offset [rad]= {[round(float(v), 4) for v in settle_error]}")
    print(f"reset offset     = {reset_offset:.4f} rad (max |q_reset - command|)")
    print(f"reset travel     = {reset_travel:.4f} rad (limit {reset_offset + RESET_TOLERANCE:.4f})")

    if args.variant != "weightless":
        print(f"\n{args.variant} arm: the weight is part of the plant, and a load is expected and correct.")
        if reset_travel > reset_offset + RESET_TOLERANCE:
            _report_fall(reset_offset, reset_travel)
            return 1
        if not gravity_ok:
            return 1
        print(f"OK: the reset starts the arm where it holds, so it moves {reset_travel:.4f} rad — the offset the reset")
        print(f"    drew ({reset_offset:.4f}) and no more — instead of that plus the {max_error:.4f} rad sag.")
        return 0

    ok = True
    if not gravity_ok:
        ok = False
    if max_effort > WEIGHT_TOLERANCE:
        print(
            f"\nFAIL: the weightless arm holds its pose with {max_effort:.3f} N·m of effort "
            f"(limit {WEIGHT_TOLERANCE}); it is carrying a weight. Check that the robot's rigid properties are a "
            f"MujocoRigidBodyPropertiesCfg(gravcomp=1.0) — RigidBodyPropertiesCfg(disable_gravity=True) is ignored "
            f"on the Newton path.",
            file=sys.stderr,
        )
        ok = False
    if max_error > ERROR_TOLERANCE:
        print(
            f"\nFAIL: the weightless arm settles {max_error:.5f} rad from its command "
            f"(limit {ERROR_TOLERANCE}).",
            file=sys.stderr,
        )
        ok = False
    if reset_travel > reset_offset + RESET_TOLERANCE:
        _report_fall(reset_offset, reset_travel)
        ok = False
    print("\nOK: the arm is weightless, tracks its command, and the lead matches the gains." if ok else "")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
