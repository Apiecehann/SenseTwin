"""Control the pick and tuner during the A05 expert sequence."""

import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from sensetwin.sim.backends.newton_welds import relative_pose

from .aud05_instrument import (
    HOLE_Y,
    PEG,
    STRING_X,
)
from .aud05_sensing import (
    LINE_DENSITY,
    ORIGIN,
    SCALE,
    TENSION_PER_RAD,
    track,
)
from .aud05_sequence import sequence
from .d06_control import recalibrate
from .servos import aloha_top_down
from .task_kit import (
    poise_ready,
)


def controller(ctx, bank):
    for arm in (ctx.servo.left, ctx.servo.right):
        recalibrate(arm)
    par = ctx.ep_spec.params
    ctx.target_hz = par.get("target_hz", 440.0)
    ctx.initial_cents = par.get("initial_cents", -20.0)
    f_init = ctx.target_hz * 2 ** (ctx.initial_cents / 1200.0)
    initial_tension = (2 * SCALE * f_init) ** 2 * LINE_DENSITY
    uk = ctx.scene["ukulele"]
    uk.write_joint_state_to_sim(
        uk.data.default_joint_pos, uk.data.default_joint_vel
    )
    uk.set_joint_position_target(uk.data.default_joint_pos.torch.clone())
    ctx.bearing_hz = f_init
    ctx.gear_parked = False
    body_id = uk.find_bodies("Soundbox")[0][0]
    button_id = uk.find_bodies("Button")[0][0]
    bank.reset()

    neutral = mount(ctx, bank)
    disengage, turn, couple = gear(ctx, uk, bank, body_id, button_id)
    track(ctx, uk, initial_tension, disengage)
    return sequence(ctx, neutral, disengage, turn, couple)


def mount(ctx, bank):
    arm = ctx.servo.left
    pick_neutral = aloha_top_down("left", yaw=math.pi, device=ctx.device)
    tool_rotation = (
        arm.hand_rot()[0].detach().cpu().numpy()
        @ pick_neutral.detach().cpu().numpy().T
        @ np.diag([-1.0, -1.0, 1.0])
    )
    base = arm.tool_pos()[
        0
    ].detach().cpu().numpy() - tool_rotation @ np.array([0, 0, 0.018])
    q = Rotation.from_matrix(tool_rotation).as_quat()
    pick_pose = torch.tensor(
        [[*base, *q]], device=ctx.device, dtype=torch.float32
    )
    ctx.scene["plectrum"].write_root_pose_to_sim(pick_pose)
    ctx.scene["plectrum"].write_root_velocity_to_sim(
        torch.zeros((1, 6), device=ctx.device)
    )
    bank.set_enabled(
        "pick_grasp",
        True,
        relative_poses=relative_pose(
            arm.robot.data.body_link_pose_w.torch[:, arm.hand_id], pick_pose
        ),
    )

    # Start recording with the grippers poised above their work. Settle
    # both arms with their normal servo and the pick already mounted.
    ready = [
        (
            arm,
            ORIGIN + [-STRING_X - 0.014, -HOLE_Y + 0.017, 0.185],
            pick_neutral,
            0.016,
        ),
        (
            ctx.servo.right,
            ORIGIN + PEG + [0, 0, 0.110],
            aloha_top_down("right", yaw=-math.pi / 2, device=ctx.device),
            0.030,
        ),
    ]
    poise_ready(ctx, ready, steps=105, symmetric_jaws=False)

    return pick_neutral


def gear(ctx, uk, bank, body_id, button_id):
    ctx.plucks = []
    ctx.pluck_phases = set()
    ctx.wrist_angle = 0.0
    ctx.previous_tip = None

    def angle():
        return float(uk.data.joint_pos.torch[0, 0].item())

    ctx.clutched = False
    ctx.turn_stop = None
    ctx.pad_seen = set()
    ctx.clutch_strokes = 0

    def brake(c, enable):
        if enable == c.gear_parked:
            return
        links = uk.data.body_link_pose_w.torch
        bank.set_enabled(
            "gear_brake",
            enable,
            relative_poses=relative_pose(
                links[:, body_id], links[:, button_id]
            )
            if enable
            else None,
        )
        c.gear_parked = enable

    # The worm gear holds its unloaded starting angle during approach and grip.
    brake(ctx, True)

    def disengage(c):
        if c.clutched:
            bank.set_enabled("peg_clutch", False)
            c.clutched = False
        brake(c, True)

    def stop_at_pitch(c, _time):
        if c.turn_stop is None:
            return
        goal, direction = c.turn_stop
        if direction * (goal - angle()) <= 0.006:
            disengage(c)
            c.turn_stop = None

    ctx.on_contact_substep = stop_at_pitch

    def listen_and_turn(c):
        if c.plucks:
            turn(c, angle, disengage, brake)

    def couple_and_turn(ctx):
        if not ctx.clutched and len(ctx.pad_seen) == 2:
            tuner = ctx.servo.right
            hand = tuner.robot.data.body_link_pose_w.torch[:, tuner.hand_id]
            button = uk.data.body_link_pose_w.torch[:, button_id]
            bank.set_enabled(
                "peg_clutch",
                True,
                relative_poses=relative_pose(hand, button),
            )
            ctx.clutched = True
            ctx.clutch_strokes += 1
        listen_and_turn(ctx)

    return disengage, listen_and_turn, couple_and_turn


def turn(c, angle, disengage, brake):
    hz = c.plucks[-1]["f0_hz"]
    d_tension = (2 * SCALE) ** 2 * LINE_DENSITY * (c.target_hz**2 - hz**2)
    # A pluck supplies the pitch error, and the shaft encoder measures
    # the corresponding incremental rotation at the physical tuning peg.
    goal = c.plucks[-1]["shaft_rad"] + d_tension / TENSION_PER_RAD
    delta = goal - angle()
    within_band = abs(1200 * math.log2(hz / c.target_hz)) < 0.6
    if all((within_band, c.gear_parked)) or abs(delta) < 0.025:
        disengage(c)
        c.turn_stop = None
        return
    brake(c, False)
    c.turn_stop = (goal, math.copysign(1.0, delta))
    c.wrist_angle = float(np.clip(c.wrist_angle + 1.1 * delta, -2.42, 2.42))
