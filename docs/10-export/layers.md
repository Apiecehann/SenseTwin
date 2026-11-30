# 10 Export — the three layers, the episode container and the space

## 1. Three layers, chosen independently
```
run's recording (11)  ->  episodes  ->  space (joint | ee)  ->  representation (absolute | relative | delta)  ->  format (hdf5 | lerobot | zarr)
```
Each layer answers one question and knows nothing of the others: a writer never sees a representation, nor a
representation a file. `export/spaces.py` says *which numbers describe the robot*, `export/representations.py` says
*what each action is written relative to*, `export/writers/` says *which file they land in*. 2 x 3 x 3 = **18
combinations**, and `tools/run_task.py --export` writes one directory per combination under
`<run>/datasets/<space>-<representation>/<format>/`, indexed by `datasets.json`.

**Where the episodes come from is a fourth layer, not one of these three.** They are read out of the run's recording by
`export/readers/recording.py` (`docs/11-recording` §7): the file is the archive, an episode is the run of rows its
closing line counted, and the layers above never learn a file was involved. `tools/convert_run.py` makes the same
conversion on its own, with neither a simulator nor a GPU.

The three layers are pure: **numpy only**, no torch, no simulator — the conversions and all three file formats are
testable in milliseconds on a machine with no GPU. The recorder is a separate file (§6).

## 2. The episode container
`RobotSpec(name, arms)` where each `ArmSpec(name, joint_names, gripper_joint_names, gripper_command_names, ee_body)`.
**A robot is a tuple of arms**: `num_arms` is 1 today and 2 for a bimanual robot, and every array is laid out per-arm,
so the second arm is a second block, not a second code path; nothing in the export path branches on the count.

`Episode` holds one demonstration as arrays, all `(T, ...)` float32:

| Array | Shape | Meaning |
|---|---|---|
| `state_joint` | `(T, J)` | measured arm joint positions [rad], arm-major |
| `state_gripper` | `(T, G)` | raw gripper joint coordinates — Panda prismatic [m], Robotiq drivers [rad] |
| `action_joint` | `(T, J)` | commanded arm joint targets [rad] |
| `action_gripper` | `(T, C)` | commanded gripper channels [-1, 1] — **one** per gripper |
| `ee_state` | `(T, A, 7)` | measured tool poses, position then `xyzw` quaternion |
| `ee_action` | `(T, A, 7)` | tool poses of the commanded target, or `None` |

The measured and commanded gripper sides differ in width and unit — a raw joint coordinate (metres or radians) against a `[-1, 1]`
width command — so `Episode` keeps them in separate arrays, not one `gripper` block (§4).

`action_joint` is the **resolved** target, what the action term wrote to the articulation, not the raw policy channel:
the arm term is `JointPositionAction(scale=0.5, use_default_offset=True)`, so its raw channel is
`(target - default) / 0.5` — a scaled offset from a *pose*, not an angle in any particular unit. A controller whose
answers are *targets* therefore undoes that coding before the term reads its channel: the scripted expert does it inline
(`control/scripted.py`) and a model does it through `policy.actions`, where the space the answers are in is read off the
checkpoint rather than assumed. The gripper's block needs nothing undone — its recorded value *is* its channel.

## 3. Layer 1 — the space
Two spaces, each producing a `(T, D)` state vector, a `(T, D')` action vector, and a `ChannelLayout` saying what each
block *is*:

| Space | state channels | action channels | needs |
|---|---|---|---|
| `joint` | 7 arm joints [rad] + 2 finger joints [m] = **9** | 7 arm joint targets [rad] + 1 gripper command = **8** | nothing |
| `ee` | tool position (3) + tool quaternion (4) + 2 finger joints = **9** | tool position (3) + tool quaternion (4) + 1 gripper command = **8** (6 + 1 under a tangent representation) | forward kinematics |

Channel names are the arm's own joint names with the arm prefixed — `arm.panda_joint1`, `arm.ee_position.x`,
`arm.gripper`, one per channel — so a column says which joint it is without a separate table.

Three kinds cover every channel: `POSITION` (a vector in a metric space), `ROTATION` (four consecutive quaternion
channels) and `COMMAND` (a bounded command).

**The `ee` space refuses rather than approximates.** Its action side is the tool pose of the *commanded* joint target,
which is a different number from the pose the arm reached — a position servo realises about a sixth of a commanded step
at this stack's gains (`hardware.kinematics.servo_lead_factor`). On a recording whose tool poses were not evaluated,
`build_channels` raises naming forward kinematics rather than exporting the measured pose under the action's name.
