"""Verify that cuRobo actually runs here, by driving :class:`hardware.planning.CuRoboPlanner` end to end.

cuRobo is importable but was **not runnable** until a CUDA kernel backend was installed: every FK/IK call needs either
``cuda.core`` (runtime compilation) or a compiled pybind backend, and this environment had neither. So this tool exists
to answer a question a plain import cannot — does a solve actually return?

The check is a round trip with a known answer:

1. forward-kinematics a configuration the solver was **not** told about;
2. ask IK to recover that pose from a *different* seed, so the solver has to search;
3. feed the recovered configuration back through FK and confirm it lands on the target — this does not trust the
   error fields the solver reports about itself;
4. confirm an unreachable pose is *reported* unreachable rather than crashing or silently returning a wrong answer.

Exit code is 0 only when every check passes.

Requires a CUDA backend. If ``No curobo kernel backend available`` appears, install the CUDA 13 recipe:

    pip install "cuda-core[cu13]>=0.7" "nvidia-cuda-runtime>=13"

Usage:
    python tools/diag_curobo_ik.py [--verbose]
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

# Third Party
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# This project
from hardware.planning import CuRoboPlanner  # noqa: E402

# Perturbation applied to the nominal configuration to make a target pose the solver has to search for. Large enough
# that the seed is not already the answer, small enough to stay comfortably inside the workspace.
SEED_DELTA = (0.25, -0.20, 0.15, -0.30, 0.20, -0.15, 0.10)

# ~1.8 m from the base, well past the Franka's ~0.85 m reach.
UNREACHABLE_POSITION = (0.90, 0.90, 0.90)

# The round trip is exact to ~1e-7 m in practice; these bounds are loose on purpose so the tool fails on a real
# regression (a wrong frame, a swapped quaternion order) rather than on floating-point noise.
POSITION_TOLERANCE = 5.0e-3
ORIENTATION_TOLERANCE = 5.0e-2
ROUND_TRIP_TOLERANCE = 1.0e-2


class Report:
    """Collects pass/fail lines so one failure does not hide the rest."""

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        self.failures: list[str] = []

    def check(self, ok: bool, label: str, detail: str = "") -> bool:
        line = f"[{'ok  ' if ok else 'FAIL'}] {label}"
        if detail:
            line = f"{line}: {detail}"
        print(line, flush=True)
        if not ok:
            self.failures.append(label)
        return ok

    def note(self, text: str) -> None:
        if self.verbose:
            print(f"       {text}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", default=False, action=argparse.BooleanOptionalAction, help="print every intermediate value")
    args = parser.parse_args(argv)

    report = Report(verbose=args.verbose)

    print("=== build ===", flush=True)
    planner = CuRoboPlanner()
    print(
        f"planner built: robot={planner.robot} dof={planner.dof} "
        f"tool_frame={planner.tool_frame} seeds={planner.num_seeds}",
        flush=True,
    )
    report.note(f"joint_names={planner.joint_names}")
    report.check(planner.dof == 7, "planner models a 7-DoF arm", str(planner.dof))
    report.check(
        planner.tool_frame in planner.tool_frames,
        "tool frame is one the solver tracks",
        f"{planner.tool_frame} in {planner.tool_frames}",
    )

    print("\n=== target configuration ===", flush=True)
    seed_q = planner.default_joint_position
    target_q = seed_q.clone()
    delta = torch.tensor(SEED_DELTA, dtype=target_q.dtype, device=target_q.device)[: planner.dof]
    target_q[: delta.numel()] += delta
    lower, upper = planner.joint_limits
    target_q = torch.clamp(target_q, lower, upper)

    moved = float((target_q - seed_q).abs().max().item())
    report.check(
        moved > 1.0e-2,
        "target configuration differs from the seed",
        f"max |dq| = {moved:.4f} rad",
    )
    report.note(f"joint limits: lower={lower.tolist()}")
    report.note(f"              upper={upper.tolist()}")

    print("\n=== forward kinematics ===", flush=True)
    target_pose = planner.forward_kinematics(target_q)
    report.note(f"target position (wxyz-free) = {[round(v, 6) for v in target_pose.position.tolist()]}")
    report.note(f"target quaternion (wxyz)    = {[round(v, 6) for v in target_pose.quaternion.tolist()]}")
    report.check(
        bool(torch.isfinite(target_pose.position).all()),
        "forward kinematics returns a finite position",
    )

    print("\n=== inverse kinematics (seeded from the default, not the answer) ===", flush=True)
    first = planner.solve_pose(target_pose.position, target_pose.quaternion, seed=seed_q)
    report.note(f"first solve_time = {first.solve_time * 1e3:.1f} ms (includes kernel compilation)")
    report.check(
        first.success,
        "IK reports success for a reachable pose",
        f"position_error={first.position_error:.3e} m",
    )

    if not first.success:
        report.check(False, "IK solution available for the round trip")
        return _summarise(report)

    assert first.q is not None
    report.check(
        first.position_error < POSITION_TOLERANCE,
        "position error within tolerance",
        f"{first.position_error * 1e3:.4f} mm < {POSITION_TOLERANCE * 1e3:.1f} mm",
    )
    report.check(
        first.rotation_error < ORIENTATION_TOLERANCE,
        "orientation error within tolerance",
        f"{first.rotation_error:.3e} rad < {ORIENTATION_TOLERANCE:.3f} rad",
    )

    recovered = planner.forward_kinematics(first.q)
    round_trip = float((recovered.position - target_pose.position).norm().item())
    report.check(
        round_trip < ROUND_TRIP_TOLERANCE,
        "FK of the IK solution reproduces the target position",
        f"{round_trip * 1e3:.4f} mm < {ROUND_TRIP_TOLERANCE * 1e3:.1f} mm",
    )

    print("\n=== steady state ===", flush=True)
    second = planner.solve_pose(target_pose.position, target_pose.quaternion, seed=seed_q)
    report.note(f"second solve_time = {second.solve_time * 1e3:.1f} ms")
    report.check(
        second.solve_time < first.solve_time,
        "later solves are cheaper than the first (compilation) solve",
        f"{second.solve_time * 1e3:.1f} ms < {first.solve_time * 1e3:.1f} ms",
    )
    report.check(
        second.success and second.solve_time < 1.0,
        "steady-state solve is usable for planning",
        f"{second.solve_time * 1e3:.1f} ms",
    )
    report.note(
        f"note: the task's control period is 8.3 ms at 120 Hz, so {second.solve_time * 1e3:.1f} ms is a "
        "waypoint cost, not a per-tick cost"
    )

    print("\n=== unreachable pose ===", flush=True)
    unreachable = planner.solve_pose(
        UNREACHABLE_POSITION,
        (1.0, 0.0, 0.0, 0.0),
        seed=seed_q,
    )
    report.check(
        not unreachable.success,
        "unreachable pose is reported as a failure",
        f"success={unreachable.success} position_error={unreachable.position_error:.4f} m",
    )
    report.check(
        unreachable.q is None,
        "a failed solve returns no configuration",
        f"q={unreachable.q}",
    )

    print("\n=== contract ===", flush=True)
    raised = False
    try:
        planner.solve_pose(UNREACHABLE_POSITION)  # type: ignore[call-arg]
    except ValueError:
        raised = True
    report.check(raised, "a missing orientation is rejected rather than defaulted to identity")

    wrong_length = False
    try:
        planner.forward_kinematics([0.0] * (planner.dof + 1))
    except ValueError:
        wrong_length = True
    report.check(wrong_length, "a wrong-length configuration is rejected")

    return _summarise(report)


def _summarise(report: Report) -> int:
    print("\n=== summary ===", flush=True)
    if report.failures:
        print(f"{len(report.failures)} check(s) failed:", flush=True)
        for name in report.failures:
            print(f"  - {name}", flush=True)
        return 1
    print("cuRobo planner verified: FK/IK round trip, reachability, and steady-state timing", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 - a diagnostic should explain itself, not traceback
        traceback.print_exc()
        sys.exit(1)
