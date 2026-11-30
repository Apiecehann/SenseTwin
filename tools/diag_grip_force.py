"""Verifier: can this framework *set* a grip force at all?

Every negative result in this task's grasp history is downstream of one unanswered question. The close is
position-controlled, and the contact is far stiffer than the finger servo pressing on it, so a position command sets a
*penetration* and the force is whatever the solve equilibrates to. That is why the same commanded grip produced 1184 N
at one grasp height and 73 N at another, and why no interference could be chosen that both loads both jaws and leaves
the cup intact. A force-limited grasp needs the force to be a *function the controller can invert*. Nobody has measured
that function.

This tool measures it, as a quasi-static press:

* the cup is placed on the jaws' centre line and **held there** — its pose is rewritten every step, so it behaves as an
  infinitely heavy object. That is deliberate and it is what makes the number a *contact law* rather than a dynamics
  result: the cup cannot escape, so the force that appears is the force the penetration produces. **This is therefore
  not a grasp test**; `tools/diag_grasp.py` is. ``--free`` drops the pin so the two can be compared directly;
* the jaws then ramp from open to a floor at a controlled rate, and the steady force and the *realised* finger
  position are recorded at every step — one pass produces the whole curve, so no interpolation or re-settling is
  needed between points;
* the realised interference is reported rather than the commanded one, because the finger does not always reach its
  target: it is ``radius - actual finger position``, and the gap between the two is the finger servo losing to the
  contact.

**Where the close starts is measured too, and it is a stronger test than a correlation.** The pads are symmetric, so a
cup whose axis is ``|δ|`` off the jaws' centre line needs ``|δ|`` *more* closure before either pad touches it: first
contact happens at finger position ``p = R − d₀ − |δ|``. A press therefore also records the geometry at close-entry —
the cup's offset along the jaws' own closing axis, measured from the two finger **origins** rather than assumed from a
hand frame, plus the perpendicular offset, the vertical gap and the axis tilt. Two things follow, and both are printed:

* the onset should be *anti*-correlated with ``|δ|``, with a slope of one;
* ``p + |δ|`` should be **constant** across presses.

That second one is the discriminating test the earlier rounds lacked. If the corrected onset is flat while the raw
onset is not, the branch is in the *approach* — the arm arrives somewhere different each time — and the contact solve
is not implicated at all. If the corrected onset keeps the spread, the branch is downstream of the geometry and the
solve stays a suspect.

The verdict is deliberately about *controllability* rather than about grasping: the tool exits ``0`` when a
:data:`TARGET_FORCE` grip exists at some interference and the controller's own press rate resolves it to within
:data:`RESOLUTION_TOLERANCE` per step, which is the property that makes a force-limited close possible. A peak-force
threshold cannot express that — a ramp driven far enough past the surface always ends in hundreds of newtons.

Knobs. The contact parameters are reported from the *built* model rather than from the config, and the candidate knobs
reachable from a task config can be swept one run each: ``--substeps``, ``--integrator``, ``--mujoco-contacts``,
``--shape-margin``, ``--shape-gap``, and ``--no-reset-noise``, which zeroes the arm reset event. Newton's per-shape
``ke``/``kd`` are **not** reachable through ``isaaclab_newton.NewtonShapeCfg``, which declares only ``margin`` and
``gap`` — that is a finding, not an oversight here.

**The spread is the measurement.** With the reset noise zeroed the play scene is fully deterministic, so any remaining
variation between repeats is the solve — measured at 5.61 mm of onset spread and 10x of peak force for the identical
command (``docs/04-hardware``). That is why ``--repeat`` defaults to 5 and why the tool reports onset spread and
peak-force spread as prominently as the stiffness, and why ``--mujoco-contacts`` was worth one run even though it
leaves no usable force law: it cuts the onset spread to 2.42 mm and the peak spread to 3x.

Usage::

    python tools/diag_grip_force.py                    # the task's own configuration, proxy cups
    python tools/diag_grip_force.py --cup-spawn-mode usd
    python tools/diag_grip_force.py --free             # the cup is not held: the grasp case
    python tools/diag_grip_force.py --no-reset-noise   # identical start states: is the spread the reset or the solve?
    python tools/diag_grip_force.py --mujoco-contacts  # MuJoCo's own contact solver instead of Newton's pipeline
    python tools/diag_grip_force.py --substeps 4       # a candidate knob

**What lives where.** This file is the tool's face: ``build``, ``parser`` and ``main`` stay here -- ``build``
because a test patches ``MoveCupEnv`` on this module and it must read that name from here -- and the siblings beside it
hold the work by subject: ``tools.diag_grip_force_env`` the scene and what can be read from it,
``tools.diag_grip_force_cycle`` one press's records and the numbers they reduce to, ``tools/diag_grip_force_run`` the
presses themselves, and ``tools.diag_grip_force_report`` what a set of presses prints. Every name importable from here
before the split still is: the tool's own imports are kept, and everything that moved is re-exported below.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hardware.kinematics import finger_tool_point, quat_to_matrix  # noqa: E402
from control.scripted import GRIPPER_GRASP_FORCE, GRIPPER_PRESS_STEP, PickPlaceScriptedController  # noqa: E402
from tasks.move_cup.assets import CUP_RADIUS, CupSpawnMode, reference_cup_radius_at  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402

from tools.diag_grip_force_cycle import (  # noqa: E402
    RAMP_STEP,
    TARGET_FORCE,
    CloseEntry,
    Press,
    Sample,
    _contact_start,
    _window_fit,
    summarise,
)
from tools.diag_grip_force_env import (  # noqa: E402
    _Scene,
    _flat,
    env_jaw_max,
    report_plant,
    solver_stats,
)
from tools.diag_grip_force_report import (  # noqa: E402
    CLUSTER_WIDTH,
    MIN_BRANCH_FRACTION,
    MIN_REPEATS,
    ONSET_SPREAD_TOLERANCE,
    RESOLUTION_TOLERANCE,
    _dominant_cluster,
    print_curve,
    report,
    report_entry,
    report_solver,
)
from tools.diag_grip_force_run import (  # noqa: E402
    FORCE_ABORT,
    HOLD_STEPS,
    _aim,
    press,
)


def build(args: argparse.Namespace, floor: float) -> MoveCupEnv:
    """Builds the one-environment scene, with any candidate knob applied.

    The channel's closed endpoint is set to ``floor`` rather than to the task's grasp width. That is what lets the ramp
    drive past the object's surface at all: the endpoint *is* the grasp width for the task, so a controller cannot command
    an interference beyond it, and a contact law cannot be measured inside that limit.

    Args:
        args: Parsed command line.
        floor: Finger joint position for the channel's closed endpoint [m].

    Returns:
        The built environment.
    """
    from deps import NewtonCollisionPipelineCfg, NewtonShapeCfg
    from tasks.move_cup.cfg import GRIPPER_JOINTS, MoveCupPlayCfg

    cfg = MoveCupPlayCfg() if args.cup_spawn_mode is None else MoveCupPlayCfg(cup_spawn_mode=args.cup_spawn_mode)
    cfg.scene.num_envs = 1
    # The seed arrives **through the config**, because building the scene seeds every generator from `cfg.seed`
    # (`InstanceCfg.apply` writes it, upstream's `configure_seed` reads it) and would overwrite a `torch.manual_seed`
    # made before the build. Without this line `--seed` was a flag that changed nothing: every value ran at the task
    # config's own default, so the repeats were comparable for the wrong reason.
    cfg.seed = int(args.seed)
    # The arm is the task's (`tasks.cfg.robot_high_pd`): the contact law is measured on the plant a demonstration runs
    # on, which is the only one whose grasp is worth a number.
    # The CUDA graph is deliberately *not* overridden.
    cfg.episode.length_s = 1000.0
    cfg.episode_length_s = 1000.0
    cfg.gripper_closed_q = float(floor)
    cfg.actions.gripper_action.closed_expr = {GRIPPER_JOINTS: float(floor)}
    if args.substeps is not None:
        cfg.sim.physics.num_substeps = int(args.substeps)
    if args.integrator is not None:
        cfg.sim.physics.solver_cfg.integrator = str(args.integrator)
    if args.update_data_interval is not None:
        cfg.sim.physics.solver_cfg.update_data_interval = int(args.update_data_interval)
    if args.nconmax is not None:
        cfg.sim.physics.solver_cfg.nconmax = int(args.nconmax)
    if args.njmax is not None:
        cfg.sim.physics.solver_cfg.njmax = int(args.njmax)
    if args.iterations is not None:
        cfg.sim.physics.solver_cfg.iterations = int(args.iterations)
    if args.tolerance is not None:
        cfg.sim.physics.solver_cfg.tolerance = float(args.tolerance)
    if args.cone is not None:
        cfg.sim.physics.solver_cfg.cone = str(args.cone)
    if args.shape_margin is not None or args.shape_gap is not None:
        cfg.sim.physics.default_shape_cfg = NewtonShapeCfg(
            margin=0.0 if args.shape_margin is None else float(args.shape_margin),
            gap=0.01 if args.shape_gap is None else float(args.shape_gap),
        )
    if args.mujoco_contacts:
        # The two collision modes are mutually exclusive: MuJoCo's own contact solver replaces Newton's pipeline.
        cfg.sim.physics.solver_cfg.use_mujoco_contacts = True
        cfg.sim.physics.collision_cfg = None
    if not args.reset_noise:
        # The play scene is otherwise deterministic: cup layout noise is already zero, so the arm reset event is the
        # only per-episode randomness in it. Zeroing it makes every repeat start from the identical state, which is what
        # separates "the onset spread is reset noise" from "the onset spread is the solver".
        params = dict(cfg.events.reset_robot.params)
        params["position_range"] = (0.0, 0.0)
        params["velocity_range"] = (0.0, 0.0)
        cfg.events.reset_robot.params = params
    return MoveCupEnv(cfg)


def parser() -> argparse.ArgumentParser:
    """Returns the verifier's command line: the knob under test, and how many presses to run.

    Returns:
        The parser, so a test can read the flags without building a scene.
    """
    found = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    found.add_argument("--cup-spawn-mode", default=None, choices=[str(mode) for mode in CupSpawnMode])
    found.add_argument(
        "--free", default=False, action=argparse.BooleanOptionalAction, help="leave the cup free instead of holding it in place"
    )
    found.add_argument("--floor", type=float, default=0.020, help="finger joint position to ramp down to [m]")
    found.add_argument("--repeat", type=int, default=5, help="presses to run; the verdict uses the median stiffness")
    found.add_argument(
        "--seed",
        type=int,
        default=7,
        help="the run's seed: it decides the sampled layout and the reset noise",
    )
    found.add_argument("--substeps", type=int, default=None)
    found.add_argument("--integrator", default=None, choices=("euler", "implicitfast", "rk4"))
    found.add_argument("--update-data-interval", type=int, default=None, help="steps between MuJoCo Data refreshes")
    found.add_argument("--nconmax", type=int, default=None, help="contact budget per world")
    found.add_argument("--njmax", type=int, default=None, help="constraint budget per world")
    found.add_argument("--iterations", type=int, default=None, help="solver iteration cap")
    found.add_argument("--tolerance", type=float, default=None, help="solver convergence tolerance")
    found.add_argument("--cone", default=None, choices=("pyramidal", "elliptic"))
    found.add_argument("--shape-margin", type=float, default=None)
    found.add_argument("--shape-gap", type=float, default=None)
    found.add_argument(
        "--mujoco-contacts", default=False, action=argparse.BooleanOptionalAction, help="use MuJoCo's own contact solver"
    )
    found.add_argument(
        "--reset-noise",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="let the arm reset event draw its noise (the default); --no-reset-noise zeroes it, so every repeat "
        "starts from the identical state",
    )
    return found


def main() -> int:
    """Runs the verifier.

    Returns:
        ``0`` when the contact produces a bounded force the controller could invert.
    """
    found = parser()
    args = found.parse_args()
    if args.repeat < 1:
        found.error("--repeat must be at least 1")

    env = build(args, args.floor)
    scene = _Scene(env)
    print("plant:")
    report_plant(env)
    print(f"  reset noise      {'zeroed (every repeat starts identically)' if not args.reset_noise else 'as the task declares it (+/-0.10 rad on every arm joint)'}")

    presses: list[Press] = []
    solver: dict[str, float] = {}
    for index in range(args.repeat):
        samples, held, drift, entry, worst = press(env, scene, args.floor, free=args.free)
        for key, value in worst.items():
            solver[key] = max(solver.get(key, 0.0), value)
        summary = summarise(samples, drift, entry)
        if index == 0 and summary is not None:
            print_curve(samples, summary, held, scene.plate_radius())
        if summary is None:
            print(f"  repeat {index}: the jaws never passed through the range a grip uses "
                  f"(peak {max(sample.force for sample in samples):.3f} N)")
            continue
        presses.append(summary)

    report_solver(env, solver)
    report_entry(presses)
    ok = report(presses, scene.plate_radius(), free=args.free, attempts=args.repeat)
    if ok:
        return 0
    print(
        "\nNOT YET: see the settable / repeatable lines above. A settable contact with a non-repeatable onset means the "
        "grip force is controllable and the *approach* is not, which needs a different fix from a stiffness sweep. The "
        "onset moves 4.0-8.7 mm between runs of the identical command, against a clearance budget of about 10 mm per "
        "side.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
