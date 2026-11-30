"""Verifier: does the scripted controller actually grasp and place the cup?

The scripted tier is the framework's only *non-teleporting* evidence that the task's physics can be solved, so its
outcome deserves a permanent checker rather than a throwaway probe. This runs the play scene through the whole cycle
and reports:

* every phase against the tolerance it declares;
* the cup's final geometry against the task's **own** success predicate, plus the latch the environment keeps;
* the gripper's contact forces, which are what distinguish a grasp from a near miss;
* **what the close did, against the criterion it was supposed to stop on** — how far it pressed past first contact, what
  the *weaker* jaw reached against the 15 N criterion, and whether that criterion was ever satisfied. Without those
  three, a bare "it did not grasp" conflates three different failures: the jaws never finding the object, finding it and
  never reaching the force, or reaching it and then losing it. A sweep of grasp heights cannot address the first two, so the two have
  to be separated before any sweep is read;
* **whether the episode ended and reset underneath the measurement**, which is not a detail: a terminated environment
  puts the cup back at its spawn point, so an end-of-run metric read without draining says "the cup never moved" when
  the truth is "the cup was thrown out of the workspace". This tool reported the spawn distance as a grasp failure for
  two rounds before that was noticed.

**A single run is not evidence.** Measured on this contact configuration, four runs of the identical deterministic
scene gave a launch, a 33 mm lift, a 781 m ejection and a fall-through — the solver is not reproducible run to run, so
one episode carries the confidence of a statistic without being one. ``--repeat`` runs the cycle several times, in fresh
episodes, and reports the **outcome distribution**; use it before believing any comparison. See ``docs/04-hardware``.

Exit code is ``0`` only when the task's success predicate is satisfied — by *every* repeat when ``--repeat`` is used,
because a scripted demonstration that works one time in four is not a demonstration. So this is red today, and is
meant to be.

Usage::

    python tools/diag_grasp.py                    # verdict only
    python tools/diag_grasp.py --verbose          # per-phase and per-step detail
    python tools/diag_grasp.py --every 2          # per-step lines every 2 steps, for a close-up of the grasp
    python tools/diag_grasp.py --closed-q 0.028   # sweep the commanded grasp width
    python tools/diag_grasp.py --repeat 8 --noise 0.030   # outcome distribution over sampled layouts
    python tools/diag_grasp.py --repeat 8 --noise 0.030 --seed 7   # seeded: share the layouts between runs

**Seeding is not a convenience.** Two runs of the identical `--sweep-z 0.0725 --repeat 12 --noise 0.030` command
reported **6/12** and **0/12** grasps, because this tool did not seed and each run therefore sampled a *different* set of
layouts. A rate difference between two such runs cannot be attributed to the solver, to the height, or to anything else.
`--seed` defaults to 7, and every cycle's sampled layout is printed, so a comparison can be shown to be fair rather than
assumed to be.

**What lives where.** This file is the tool's face: ``main`` keeps the stages of a measurement in their order and calls
each one, and the siblings beside it hold the work by subject -- ``tools/diag_grasp_env`` the scene and its geometry,
``tools/diag_grasp_cycle`` the cycle's record and the pure measurements over it, ``tools/diag_grasp_run`` the cycles
themselves, ``tools/diag_grasp_report`` what a cycle and a distribution print, and ``tools/diag_grasp_sweep`` the
grasp-height sweep. Every name importable from here before the split still is: the tool's own imports are kept, and
everything that moved is re-exported below.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hardware.kinematics import finger_tool_point  # noqa: E402
from hardware.robots.franka import FRANKA_EE_BODY  # noqa: E402
from control.scripted import APPROACH_PHASES, GRIPPER_GRASP_FORCE, PHASES, PickPlaceScriptedController  # noqa: E402
from runtime.cfg import DEFAULT_PHYSICS_PRESET, InstanceCfg  # noqa: E402
from tasks.cfg import CONTACT_SENSOR  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402

from tools.diag_grasp_cycle import (  # noqa: E402
    HOLD_PHASES,
    PALM_CONTACT_FORCE,
    REPORT_EVERY,
    Cycle,
    _Scene,
    hand_relative_slip,
    resolved_close_budget,
    tilt_degrees,
)
from tools.diag_grasp_env import _report_grasp_geometry, build  # noqa: E402
from tools.diag_grasp_report import _report_close, report_cycle, report_distribution  # noqa: E402
from tools.diag_grasp_run import cycle_seed, run_cycle, run_cycles  # noqa: E402
from tools.diag_grasp_sweep import _closed_width_for, _median, report_sweep  # noqa: E402


def main() -> int:
    """Runs the verifier.

    Returns:
        ``0`` when the scripted controller satisfies the task's success predicate — for every repeat, if repeated.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Derived from the enum rather than listed: the choices used to be the literals ``("proxy", "usd")``, so adding a
    # spawn mode to the task left this tool unable to ask for it while every other consumer already could.
    from tasks.move_cup.assets import CupSpawnMode

    parser.add_argument("--verbose", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--every", type=int, default=REPORT_EVERY, help="steps between per-step lines")
    parser.add_argument("--closed-q", type=float, default=None)
    parser.add_argument("--close-step", type=float, default=None, help="pace the close at this many m per control step")
    parser.add_argument("--grasp-z", type=float, default=None, help="finger-midpoint height above the cup's origin [m]")
    parser.add_argument(
        "--sweep-z",
        type=str,
        default=None,
        help="comma-separated grasp heights to compare over --repeat episodes each, e.g. 0.045,0.055,0.065",
    )
    parser.add_argument("--repeat", type=int, default=1, help="episodes to run; >1 reports a distribution")
    parser.add_argument("--noise", type=float, default=None, help="cup xy reset noise half-range [m]")
    parser.add_argument(
        "--approach",
        default=None,
        choices=("top", "side"),
        help="'top' descends onto the cup (default); 'side' comes in horizontally, which the palm geometry requires",
    )
    parser.add_argument(
        "--side-reach",
        type=float,
        default=None,
        help="override the side grasp's tool retraction from the cup's axis [m]",
    )
    parser.add_argument(
        "--side-height",
        type=float,
        default=None,
        help="override the height above the cup's origin a side grasp closes at [m]",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="torch seed, so two runs draw the *same* sampled layouts and their rates are comparable",
    )
    parser.add_argument(
        "--cup-spawn-mode",
        default=None,
        choices=[str(mode) for mode in CupSpawnMode],
        help="what to put on the table: 'cube' (the task's own default), 'proxy' = procedural cylinder, "
        "'usd' = the reference truncated-cone cup; omitted, the task config decides",
    )
    parser.add_argument(
        "--point-contacts",
        default=False, action=argparse.BooleanOptionalAction,
        help="run the GJK/MPR point-contact baseline instead: the same scene with hydroelastic off",
    )
    parser.add_argument(
        "--condim",
        type=int,
        default=None,
        help="contact dimension for the objects' colliders; 3 = MuJoCo's default (no torsional or rolling moment)",
    )
    parser.add_argument(
        "--mu-rolling",
        type=float,
        default=None,
        help="rolling friction lever arm [m]; inert below condim 6",
    )
    parser.add_argument(
        "--mu-torsional",
        type=float,
        default=None,
        help="torsional friction lever arm [m]; inert below condim 4",
    )
    parser.add_argument(
        "--close-budget",
        type=int,
        default=None,
        help="steps the close phase may take; see control.scripted.CLOSE_BUDGET (default 60)",
    )
    parser.add_argument(
        "--horizon",
        type=float,
        default=None,
        help="episode length [s]; default is unbounded (1000 s) so a cycle is never cut by the horizon. Pass the "
        "task's own 8.0 to measure whether the cycle fits inside the horizon the registered task declares",
    )
    parser.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="capture the physics step in a CUDA graph; the task ships it on, and --no-cuda-graph is the eager path, "
        "which is a different physical realisation rather than a slower copy of the same one",
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")

    # Seeded by default, and that is a correction rather than a convenience. Two runs of the identical
    # `--sweep-z 0.0725 --repeat 12 --noise 0.030` command reported **6/12** and **0/12** grasps, because this tool did
    # not seed: each run sampled a *different* set of layouts, so the difference could not be attributed to the solver,
    # to the height, or to anything else. With a fixed seed the layouts are held and the remaining spread is the
    # scene's own. The sampled layout of every cycle is printed so that claim stays checkable.
    torch.manual_seed(int(args.seed))

    # A sweep with identical layouts would compare samples of the same episode, so it defaults to the task's own reset
    # noise unless the caller says otherwise.
    noise = args.noise if args.noise is not None else (0.030 if args.sweep_z else None)
    env = build(
        args.closed_q,
        noise,
        args.close_step,
        args.grasp_z,
        args.cup_spawn_mode,
        args.approach,
        args.side_reach,
        args.side_height,
        hydroelastic=not args.point_contacts,
        condim=args.condim,
        mu_torsional=args.mu_torsional,
        mu_rolling=args.mu_rolling,
        cuda_graph=args.cuda_graph,
        horizon=args.horizon,
    )
    scene = _Scene(env)
    # `None` is the controller's own default, which *derives* the budget from this object's endpoints and press; an
    # explicit value is used exactly. Passing the module constant here instead would make the tool's default the
    # historical 60 rather than the object's own ramp length, which is the bug the derivation exists to remove.
    controller = PickPlaceScriptedController(close_budget=args.close_budget)
    print(f"seed = {args.seed}, layouts {'sampled +/-%.3f m' % noise if noise else 'deterministic'}, "
          f"approach {env.cfg.grasp_approach}, cuda graph {bool(env.cfg.sim.physics.use_cuda_graph)}, "
          f"close budget {resolved_close_budget(env, controller)} steps, "
          f"horizon {env.cfg.episode.length_s:g}s")
    if noise:
        # The one line that makes two runs comparable: with per-cycle pinning, cycle i is the *same* layout whichever
        # configuration is being measured, so a rate difference is the configuration and not a different draw.
        print(f"per-cycle seeds {cycle_seed(args.seed, 0)}..{cycle_seed(args.seed, max(args.repeat, 1) - 1)} "
              f"(cycle i is the same layout in every run)")
    if args.condim is not None or args.mu_rolling is not None or args.mu_torsional is not None:
        print(f"contact condim {env.cfg.contact_condim}, mu_torsional {env.cfg.contact_mu_torsional}, "
              f"mu_rolling {env.cfg.contact_mu_rolling}")
    if args.side_reach is not None:
        print(f"side tool retraction = {args.side_reach * 1000:.2f} mm")
    _report_grasp_geometry(env)
    if args.side_height is not None:
        print(f"side grasp height = {args.side_height * 1000:.2f} mm, commanded width "
              f"{float(env.cfg.gripper_closed_q) * 1000:.2f} mm")

    if args.sweep_z:
        heights = [float(value) for value in args.sweep_z.split(",") if value.strip()]
        if not heights:
            parser.error("--sweep-z needs at least one height")
        passed = report_sweep(env, scene, controller, heights, max(args.repeat, 1), args.seed)
    elif args.repeat == 1:
        cycle = run_cycles(scene, controller, 1, args.seed, verbose=args.verbose, every=args.every)[0]
        passed = report_cycle(env, scene, cycle)
    else:
        cycles = run_cycles(scene, controller, args.repeat, args.seed)
        passed = report_distribution(cycles, args.noise)

    if passed:
        print("\nOK: the scripted controller grasped and placed the cup.")
        return 0
    print(
        "\nNOT YET: the scripted controller does not satisfy the task's success predicate. "
        "See docs/04-hardware for the current blocker.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
