"""Running one press: aim the arm, then ramp the jaws past the object's surface.

``_aim`` drives the scripted controller to its close phase and returns the arm command to freeze; ``press`` holds that
command, ramps the gripper channel from open to the floor, and records every step. What comes back is a trace for the
reduction to read, not a verdict.
"""

from __future__ import annotations

import numpy as np
import torch

from control.scripted import PickPlaceScriptedController
from tasks.move_cup.env import MoveCupEnv

from tools.diag_grip_force_cycle import RAMP_STEP, CloseEntry, Sample
from tools.diag_grip_force_env import _Scene, solver_stats


HOLD_STEPS = 60
"""Control steps to hold at the floor after the ramp ends [-], to show whether the force settles or keeps climbing."""


FORCE_ABORT = 2000.0
"""Force at which the ramp is abandoned [N]. A pinned object has nowhere to go, so a runaway here is a solver
instability rather than a physical result, and it is worth reporting as one instead of reading a NaN three steps
later."""


def _aim(env: MoveCupEnv, controller: PickPlaceScriptedController) -> torch.Tensor:
    """Runs the scripted controller's approach and descent, and returns the arm command to freeze.

    The arm does **not** start near the cup: the grasp-ready configuration puts the finger origins at ``z = 0.417 m``,
    415 mm above the cup, and the scripted controller descends to the grasp point with its damped-least-squares servo. A
    press measurement that placed the object under the arm as it starts would measure the jaws closing on air 40 cm
    above a cup — which is what the first version of this tool did.

    The arm command from the last descent step is returned and held constant for the rest of the ramp, so the arm stays
    where the task put it while the gripper is driven separately.

    Args:
        env: The environment.
        controller: The scripted controller, freshly reset.

    Returns:
        ``(action_dim,)`` arm command to repeat, with the gripper channel left for the caller.
    """
    action: torch.Tensor | None = None
    for _ in range(controller.total_steps):
        action = controller.act(env)
        if controller.last_phase == "close":
            break
        env.step(action)
    if action is None or controller.last_phase != "close":
        raise RuntimeError(f"the scripted controller never reached its close phase (stopped in {controller.last_phase!r})")
    return action.clone()


def press(
    env: MoveCupEnv,
    scene: _Scene,
    floor: float,
    *,
    free: bool,
    hold_steps: int = HOLD_STEPS,
) -> tuple[list[Sample], torch.Tensor, float, CloseEntry, dict[str, float]]:
    """Aims the arm at the cup, then ramps the jaws closed past the object's surface, recording every step.

    The ramp drives the *channel* from fully open to fully closed, with the channel's closed endpoint lowered to
    ``floor`` first (see :func:`build`). That is not a trick to get more travel: the endpoint is the grasp width, so a
    controller running this task cannot command the jaws past it at all, and the interference is a config-level choice.
    Measuring a contact law needs to go beyond it.

    Args:
        env: The environment.
        scene: Resolved scene handles.
        floor: Finger joint position the channel's closed endpoint was set to [m].
        free: Leave the cup free instead of holding it where the approach left it.
        hold_steps: Control steps to hold at the floor once the ramp ends, to see whether the force settles [m].

    Returns:
        ``(samples, held pose, cup drift, close-entry geometry, solver maxima)`` — the ramp, the pose the cup was held
        at, how far the cup moved [m], where the jaws found the object, and the largest solver iteration and contact
        counts seen during it.
    """
    env.reset()
    env.drain_episodes()
    controller = PickPlaceScriptedController()
    action = _aim(env, controller)
    open_width = float(env.cfg.gripper_open_q)
    span = open_width - floor
    held = (
        env.scene[scene.target_name]
        .data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0, 0]
        .clone()
    )
    link_pose = env.scene["robot"].data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)
    tool = scene.tool.position(link_pose)[0]
    entry = scene.entry(held)
    print(f"  after approach   tool (finger origins) at z={float(tool[2]):.4f} m, "
          f"{float(tool[2]) - float(held[2]):.4f} m above the cup's origin; "
          f"jaws at {[round(float(v), 4) for v in scene.fingers()]}; "
          f"cup {entry.axis_offset * 1000:+.3f} mm along the closing axis, "
          f"{entry.lateral_offset * 1000:.3f} mm across it")

    def step(channel: float) -> None:
        action[:, -1] = float(channel)
        if not free:
            # Hold the cup where the approach found it, so the measurement is of the contact law rather than of the
            # ejection dynamics that have dominated every previous close.
            env.scene[scene.target_name].write_root_link_pose_to_sim_index(
                root_pose=held.unsqueeze(0), env_ids=None
            )
        env.step(action)

    samples: list[Sample] = []
    steps = max(1, int(round(span / RAMP_STEP)))
    worst: dict[str, float] = {}
    for index in range(steps + 1 + hold_steps):
        channel = 1.0 - 2.0 * min(index, steps) / steps
        step(channel)
        position = float(env.scene["robot"].data.joint_pos.torch.reshape(env.num_envs, -1)[0, scene.finger_ids[0]])
        force = scene.jaw_force()
        samples.append(Sample(target=floor + 0.5 * (channel + 1.0) * span, position=position, force=force))
        for key, value in solver_stats(env).items():
            if key.endswith("_max"):
                worst[key] = max(worst.get(key, 0.0), value)
        if not np.isfinite(force) or force > FORCE_ABORT:
            print(f"    ramp aborted at step {index}: force {force:.1f} N, finger at {position * 1000:.3f} mm")
            break

    cup = env.scene[scene.target_name].data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0, 0, :3]
    drift = float(torch.linalg.norm(cup - held[:3]))
    return samples, held, drift, entry, worst
