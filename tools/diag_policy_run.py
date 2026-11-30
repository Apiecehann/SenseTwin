"""How far a recorded run got: the object's distance to its goal, read out of the observation columns.

A `--export` run records the task's observation groups, and for this family the object's position, the goal's position
and the commanded side are in the **privileged** group - the one a controller on the robot does not get and a diagnostic
may read. So a run of **any** controller - the scripted expert, a trained policy, a random one - can be asked how close
it came without a single extra line of code in the environment: the columns are already in the dataset the run wrote.

::

    python tools/diag_policy_run.py runs/<task>/<run>/datasets/joint-absolute/hdf5
    python tools/diag_policy_run.py <dataset> --object privileged.cube_pos_in_base

The object's term is **named**, and `--object` is how a family whose object is not a cup is read: the two families in
this repository record `privileged.cup_pos_in_base` and `privileged.cube_pos_in_base`, and the goal block is the same in
both, so one flag selects the object and the default is the cup. A dataset recorded before the object's state moved out
of the ``policy`` group names the same block `policy.cup_pos_in_base`, and `--object` is what reads one of those too.

What it reports, per episode and then over all of them:

* **the final distance to the goal** [m]: the object's position against a point `goal_gap` to the commanded side of the
  reference cup, which is the same quantity the shaping reward uses and the one the success predicate is a threshold of;
* **the closest it ever came** [m] and the step it happened on, because a run that arrives and then leaves is a
  different failure from one that never arrives;
* **the object's height above the table** [m] at its highest and at the end, which separates "picked up and put down
  wrong" from "never picked up";
* **the reward-bearing return** the run itself logged, so the kinematics and the score can be read side by side.

The observation's `cup_pos_in_base` and `goal_pos_in_base` are in the *robot's base frame*, so distances are
frame-independent differences and no world transform is needed. `goal_pos_in_base` is built from the reference cup's
live pose plus the side sign, so it moves if the reference cup moves - which is a fact about the run, not an error in
the reading.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from export import ExportError, read_dataset  # noqa: E402

CUP = "privileged.cup_pos_in_base"
GOAL = "privileged.goal_pos_in_base"


def _columns(dataset, object_term: str = CUP) -> tuple[int, int]:
    """Returns the first channel of the object's position block and of the goal's.

    The block names are the *task's* term names and the channels inside a term are numbered, so the layout is asked
    where each block starts rather than a channel name being spelled out: `privileged.cup_pos_in_base.x` is a name this
    repository uses for an observation term, and `arm.ee_position.x` is the one it uses for a tool position.

    Args:
        dataset: The dataset.
        object_term: The observation block naming the manipulated object's position. The families name it differently
            (`privileged.cup_pos_in_base`, `privileged.cube_pos_in_base`); the goal block is the same in both.

    Returns:
        ``(object_start, goal_start)``, each the first of three consecutive channels.

    Raises:
        ExportError: If the dataset does not carry both, naming the blocks it does carry.
    """
    from export import ExportError

    try:
        return dataset.state_layout.block(object_term).offset, dataset.state_layout.block(GOAL).offset
    except ExportError:
        raise ExportError(
            "observation",
            f"this dataset's observation blocks are {list(dataset.state_layout.names)}, which do not include "
            f"{object_term} and {GOAL}; it was recorded without the task's observation group, so there is nothing to "
            f"measure here",
        ) from None


def report(dataset, object_term: str = CUP) -> dict:
    """Returns the run's kinematics, per episode and summarised.

    Args:
        dataset: The dataset a ``--export`` run wrote.
        object_term: The observation block naming the manipulated object's position.

    Returns:
        ``{"episodes": [...], "summary": {...}}``, all distances in metres and all steps in control steps.
    """
    from export.spaces import ChannelKind

    cup_at, goal_at = _columns(dataset, object_term)
    joints_at = dataset.state_layout.block("arm.joints").offset
    # The commanded channel is the action's last block, and it is named rather than assumed to be one wide: a gripper
    # command is a *command* and not a position, which is the distinction the exporter's channel kinds exist for.
    command = dataset.action_layout.blocks[-1]
    episodes = []
    for row in dataset.rows:
        cup = row.state[:, cup_at : cup_at + 3].astype(np.float64)
        goal = row.state[:, goal_at : goal_at + 3].astype(np.float64)
        distance = np.linalg.norm(cup - goal, axis=1)
        closest = int(np.argmin(distance))
        joints = row.state[:, joints_at : joints_at + dataset.robot.joint_count].astype(np.float64)
        commanded = row.action[:, command.offset : command.offset + command.width].astype(np.float64)
        episodes.append(
            {
                "index": int(row.index),
                "success": bool(row.success),
                "steps": int(row.length),
                "final_distance_m": float(distance[-1]),
                "closest_distance_m": float(distance[closest]),
                "closest_step": closest,
                "highest_cup_m": float(cup[:, 2].max()),
                "final_cup_raised_m": float(cup[-1, 2] - cup[0, 2]),
                "travelled_m": float(np.linalg.norm(cup[-1] - cup[0])),
                "arm_travel_rad": float(np.abs(joints - joints[0]).max()),
                "command_span": float(commanded.max() - commanded.min()) if commanded.size else 0.0,
                "return": float(row.extra.get("total_return", float("nan"))),
            }
        )
    finals = [episode["final_distance_m"] for episode in episodes]
    closest = [episode["closest_distance_m"] for episode in episodes]
    return {
        "episodes": episodes,
        "summary": {
            "episodes": len(episodes),
            "successes": sum(1 for episode in episodes if episode["success"]),
            "final_distance_m": {
                "median": statistics.median(finals),
                "best": min(finals),
                "worst": max(finals),
            },
            "closest_distance_m": {
                "median": statistics.median(closest),
                "best": min(closest),
            },
            "highest_cup_m": statistics.median(episode["highest_cup_m"] for episode in episodes),
            "arm_travel_rad": statistics.median(episode["arm_travel_rad"] for episode in episodes),
            "command_span": statistics.median(episode["command_span"] for episode in episodes),
            "command_channel": command.name,
            "command_kind": str(command.kind),
            "command_is_a_command": command.kind is ChannelKind.COMMAND,
            "mean_return": statistics.fmean(episode["return"] for episode in episodes),
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Reads a recorded run and prints how close it came.

    Args:
        argv: Command line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: ``0`` when the run could be read, ``3`` when the dataset has no observation to read.
    """
    parser = argparse.ArgumentParser(prog="python tools/diag_policy_run.py", description=__doc__.splitlines()[0])
    parser.add_argument("dataset", help="a dataset a --export run wrote, with the observation group recorded")
    parser.add_argument(
        "--object",
        default=CUP,
        metavar="TERM",
        help=f"observation block naming the manipulated object's position (default: {CUP}); the cube-in-plate family "
        f"records privileged.cube_pos_in_base, the goal block is the same in both, and a dataset recorded before the "
        f"object's state left the policy group names it policy.<term>",
    )
    parser.add_argument("--json", default=None, help="write the full report here as JSON")
    parser.add_argument("--quiet", default=False, action=argparse.BooleanOptionalAction, help="print the summary only")
    args = parser.parse_args(argv)

    dataset = read_dataset(args.dataset)
    try:
        payload = report(dataset, args.object)
    except ExportError as exc:
        print(f"{exc}", file=sys.stderr)
        return 3
    if not args.quiet:
        print(
            f"{'ep':>4} {'succ':>5} {'steps':>6} {'final_m':>9} {'closest_m':>10} {'closest_step':>13} "
            f"{'high_m':>8} {'arm_rad':>8} {'cmd_span':>9}"
        )
        for episode in payload["episodes"]:
            print(
                f"{episode['index']:>4} {str(episode['success']):>5} {episode['steps']:>6} "
                f"{episode['final_distance_m']:>9.4f} {episode['closest_distance_m']:>10.4f} "
                f"{episode['closest_step']:>13} {episode['highest_cup_m']:>8.4f} "
                f"{episode['arm_travel_rad']:>8.4f} {episode['command_span']:>9.4f}"
            )
    summary = payload["summary"]
    print(
        f"[diag] {summary['episodes']} episodes, {summary['successes']} succeeded; "
        f"final distance to goal: median {summary['final_distance_m']['median']:.4f} m, "
        f"best {summary['final_distance_m']['best']:.4f}, worst {summary['final_distance_m']['worst']:.4f}"
    )
    print(
        f"[diag] closest approach: median {summary['closest_distance_m']['median']:.4f} m, "
        f"best {summary['closest_distance_m']['best']:.4f}; "
        f"highest object {summary['highest_cup_m']:.4f} m; mean return {summary['mean_return']:.3f}"
    )
    print(
        f"[diag] arm travel: median {summary['arm_travel_rad']:.4f} rad of "
        f"{summary['command_channel']} ({summary['command_kind']}) span {summary['command_span']:.4f}"
    )
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
