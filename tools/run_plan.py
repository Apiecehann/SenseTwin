"""Run a plan: several tasks, and as many environments as the GPU will hold, in one process.

This is the runner that replaces a shell full of parallel Python processes. Everything a run needs is one command::

    python tools/run_plan.py --slot OSL-MoveCup-Franka-Warp-v0:256:8:scripted
    python tools/run_plan.py --slot a@OSL-MoveCup-Franka-Warp-v0:128:8:scripted \
                             --slot b@OSL-MoveCup-Franka-Warp-v0:128:8:zero
    python tools/run_plan.py --plan <run>/plan.json --physics-preset approximate
    python tools/run_plan.py --slot OSL-MoveCup-Franka-Warp-v0:64:4 --print-only

A **slot** is one task's share: how many environments, how many episodes, which controller. Slots that agree on their task
id, their config overrides and their seed collapse into one **wave** — one simulation, one scene, all of their
environments side by side — and each slot owns a contiguous range of it, driven by its own controller. That is what makes
two controllers comparable on byte-identical layouts, and what makes a layout sweep one call rather than sixteen arms.

Waves run **one after another**, because this stack permits exactly one live simulation per process (see
``runtime.cfg``): each wave's environment is closed before the next is built, which releases the singleton. So several
task ids in one command is a sequence of simulations, not several at once — and the parallelism that *is* available is
inside a wave, at the width of the GPU.

Exit code is ``0`` when every slot finished the episodes it asked for, ``2`` on a missing asset, ``3`` on a usage error
or a plan the instance cannot honour, and ``1`` otherwise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets  # noqa: E402
from logger import RunDir  # noqa: E402
from runtime.cfg import DEFAULT_PHYSICS_PRESET, PHYSICS_PRESETS, InstanceCfg, InstanceSpecError  # noqa: E402
from runtime.instance import SimInstance, describe_plan, load_plan  # noqa: E402
from runtime.plan import PlanError, RunPlan, slot_from_spec  # noqa: E402
from tasks.registry import task_ids  # noqa: E402
from visualization import VIEWER_TYPES  # noqa: E402


def build_plan(args: argparse.Namespace) -> RunPlan:
    """Builds the plan the command line asks for.

    Args:
        args: Parsed arguments, with either ``plan`` or one or more ``slot`` specifications.

    Returns:
        The plan.

    Raises:
        PlanError: If neither or both sources were given.
    """
    if args.plan and args.slot:
        raise PlanError("give either --plan or --slot, not both: they are two ways to say the same thing")
    if args.plan:
        return load_plan(args.plan)
    if not args.slot:
        raise PlanError("nothing to run: give at least one --slot, or --plan (try --list for the task ids)")
    return RunPlan(slots=tuple(slot_from_spec(text) for text in args.slot))


def main(argv: list[str] | None = None) -> int:
    """Runs the plan.

    Args:
        argv: Command line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="python tools/run_plan.py", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--slot",
        action="append",
        default=[],
        metavar="[NAME@]TASK[:ENVS[:EPISODES[:CONTROLLER[:SEED]]]]",
        help="one task's share of the run; repeatable. Slots that agree on task id, overrides and seed share one "
        "simulation",
    )
    parser.add_argument("--plan", default="", help="a JSON plan document instead of --slot")
    parser.add_argument(
        "--physics-preset", default=DEFAULT_PHYSICS_PRESET, choices=sorted(PHYSICS_PRESETS), help="named resolution"
    )
    parser.add_argument("--device", default="cuda:0", help="device the simulation runs on")
    parser.add_argument("--seed", type=int, default=7, help="instance seed, used by every slot that does not set one")
    parser.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="capture the physics step in a CUDA graph; on by default, and its own physical realisation",
    )
    parser.add_argument("--max-steps", type=int, default=20_000, help="hard cap on environment steps per wave")
    parser.add_argument("--run-root", default="runs", help="parent directory for run directories")
    parser.add_argument("--tag", default="", help="label appended to the run directory name")
    parser.add_argument("--print-every", type=int, default=1, help="print progress every N finished episodes")
    parser.add_argument(
        "--print-only",
        default=False, action=argparse.BooleanOptionalAction,
        help="show what the plan would do, and stop. The cheap way to check which slots share a wave, and that the "
        "resolution satisfies every task, before spending any GPU time",
    )
    parser.add_argument("--view", default="none", choices=("none", *VIEWER_TYPES), help="draw the run with a visualizer")
    parser.add_argument("--view-envs", type=int, default=1, help="how many environments the viewer draws")
    parser.add_argument("--view-port", type=int, default=None, help="override the viewer's serving port")
    parser.add_argument("--list", action="store_true", help="list registered task ids and exit")
    args = parser.parse_args(argv)

    if args.list:
        for task_id in task_ids():
            print(f"  {task_id}")
        return 0

    try:
        plan = build_plan(args)
        plan.validate(known_task_ids=task_ids())
    except (PlanError, KeyError) as exc:
        print(f"{exc}", file=sys.stderr)
        return 3

    print(describe_plan(plan))

    instance = InstanceCfg(
        device=args.device,
        physics_preset=args.physics_preset,
        cuda_graph=bool(args.cuda_graph),
        seed=args.seed,
        viewer=args.view,
        viewer_envs=args.view_envs,
        viewer_port=args.view_port,
    )

    if args.print_only:
        # Every wave's config is built and checked without touching the simulator: the requirement check is what this
        # flag exists for, because a plan that cannot be honoured should cost a second and not a scene build.
        from tasks.registry import load_cfg

        for wave in plan.waves():
            try:
                cfg = load_cfg(wave.task_id)()
                for slot in wave.slots:
                    for name, value in slot.overrides.items():
                        setattr(cfg, name, value)
                instance.apply(cfg, num_envs=wave.num_envs)
                instance.verify({wave.task_id: cfg.physics_requirement}, context=wave.task_id)
            except InstanceSpecError as exc:
                print(f"  wave {wave.index}: REFUSED - {exc}", file=sys.stderr)
                return 3
            preset = instance.preset()
            print(
                f"  wave {wave.index}: {wave.task_id} OK - {preset.name} resolution "
                f"({preset.physics_hz:g} Hz, {preset.solver_us:g} us step, {preset.num_substeps} sub-steps, "
                f"decimation {preset.decimation}), {wave.num_envs} envs"
            )
            # A horizon shorter than a controller's own step budget is the one misconfiguration that looks like a controller
            # failure: the episode ends, success is False, and nothing in the record says the controller was still
            # working. Measured on the scripted expert over 64 layouts: 0/64 at 8 s, 0/64 at 12 s, 63/64 at 22 s.
            for warning in SimInstance.horizon_warnings(cfg, wave, plan.names_for(wave)):
                print(f"  wave {wave.index}: WARNING - {warning}")
        return 0

    try:
        report = assets.available()
    except assets.AssetCacheError as exc:  # pragma: no cover - defensive
        print(f"asset cache problem: {exc}", file=sys.stderr)
        return 2

    run = RunDir(args.run_root, SimInstance.run_info(plan, mode="collect", tag=args.tag))
    run.write_json("assets.json", {name: {"status": state.value} for name, state in report.items()})
    print(f"[run] {run.path}")

    exit_code = 0
    try:
        outcome = SimInstance(
            instance, run=run, max_steps=args.max_steps, print_every=args.print_every
        ).run_plan(plan)
        payload = outcome.to_dict()
        run.close(payload)
        for wave in outcome.waves:
            print(
                f"[run] wave {wave.index} {wave.task_id}: {wave.steps} steps in {wave.wall_s - wave.build_s:.1f}s "
                f"on {wave.num_envs} envs (build {wave.build_s:.1f}s) = "
                f"{wave.num_envs * wave.steps / max(1e-9, wave.wall_s - wave.build_s):,.0f} env-steps/s stepping"
            )
        print(f"[run] {outcome.wall_s:.1f}s total, complete={outcome.complete}")
        if not outcome.complete:
            for wave in outcome.waves:
                for slot in wave.slots:
                    if slot.finished < slot.episodes:
                        print(
                            f"[run] WARNING: slot {slot.slot_id} finished {slot.finished}/{slot.episodes} episodes "
                            f"within {wave.steps} steps",
                            file=sys.stderr,
                        )
            exit_code = 1
    except BaseException as exc:  # noqa: BLE001 - a failed run must still leave a readable directory
        run.close({"error": f"{type(exc).__name__}: {exc}"})
        raise
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
