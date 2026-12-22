"""Bimanual pluck-and-tune servo for a passive X-axis worm-gear articulation."""

import math

import numpy as np

from sensetwin.sim.backends import ArticulationCfg, ImplicitActuatorCfg, UsdFileCfg
from sensetwin.sim.backends.newton_welds import Weld, WeldBank, relative_pose
from sensetwin.sim.backends.newton_materials import bind_materials

from .aud05_instrument import (
    HOLE_Y, PEG, REST_Y, STRING_X, instrument, neck_rest, pick,
)
from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import EpisodeSpec, pose7_from_xyzyaw, sample_arm_joint_noise
from .d06_control import recalibrate
from .servos import aloha_top_down, rot_euler
from .task_kit import (
    BimanualWaypoint,
    BimanualWaypointController,
    poise_ready,
    rigid_cfg,
    yaw_quat,
)


ORIGIN = np.array([0.435, 0.0, 0.0])
PICK_REST = (0.410, 0.275, 0.0)
SCALE = 0.337
LINE_DENSITY = 1780 * math.pi * 0.00043**2
TENSION_PER_RAD = 4.6e9 * math.pi * 0.00043**2 / 0.402 * 0.0036 / 14.0


def _pitch_error(plucks, target):
    if plucks and plucks[-1]["f0_hz"] > 0:
        return abs(1200 * math.log2(plucks[-1]["f0_hz"] / target))
    return None


def tuning():
    palm = "RobotLeft/Geometry/aloha_base_link/aloha_shoulder_link/aloha_upper_arm_link/aloha_upper_forearm_link/aloha_lower_forearm_link/aloha_wrist_link/aloha_gripper_link"
    bank = WeldBank(
        [
            Weld("pick_grasp", palm, "SoftGripPick", False),
            Weld("peg_clutch", palm.replace("RobotLeft", "RobotRight"), "SingleStringUkulele/Button", False),
            Weld("gear_brake", "SingleStringUkulele/Soundbox", "SingleStringUkulele/Button", False),
        ],
        1,
    )

    def entities():
        bank.bind()
        bind_materials({"*/aloha_*_finger_grip_pad_col*": {"mu": 0.95, "condim": 4}})
        uk = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/SingleStringUkulele",
            spawn=UsdFileCfg(usd_path=instrument()),
            init_state=ArticulationCfg.InitialStateCfg(pos=tuple(ORIGIN), joint_pos={"WormShaft": 0.0}),
            actuators={
                "passive_bearing": ImplicitActuatorCfg(
                    joint_names_expr=["WormShaft"], stiffness=0.20, damping=0.0012, effort_limit_sim=0.065
                )
            },
        )
        return {
            "ukulele": uk,
            "neck_rest": rigid_cfg("BaiguoRest", neck_rest(), tuple(ORIGIN + [0, -REST_Y, 0]), yaw_quat(math.radians(48)), kinematic=True),
            "plectrum": rigid_cfg("SoftGripPick", pick(), PICK_REST),
        }

    def sample(rng, variant_id, seed):
        hz = float(rng.uniform(388, 460))
        cents = float(rng.choice([-1, 1]) * rng.uniform(15, 23))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={"plectrum": pose7_from_xyzyaw(*PICK_REST, 0)},
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", scale_rad=0.012),
            params={"target_hz": hz, "initial_cents": cents},
        )

    def factory(ctx):
        for arm in (ctx.servo.left, ctx.servo.right):
            recalibrate(arm)
        par = ctx.ep_spec.params
        ctx.target_hz = par.get("target_hz", 440.0)
        ctx.initial_cents = par.get("initial_cents", -20.0)
        f_init = ctx.target_hz * 2 ** (ctx.initial_cents / 1200.0)
        uk = ctx.scene["ukulele"]
        uk.write_joint_state_to_sim(uk.data.default_joint_pos, uk.data.default_joint_vel)
        uk.set_joint_position_target(uk.data.default_joint_pos.torch.clone())
        ctx.bearing_hz = f_init
        ctx.gear_parked = False
        body_id = uk.find_bodies("Soundbox")[0][0]
        button_id = uk.find_bodies("Button")[0][0]
        bank.reset()
        # A pre-mounted plectrum is an end-effector tool. Establish the measured
        # palm-to-tool transform once at reset; Newton solves it throughout the episode.
        arm = ctx.servo.left
        pick_neutral = aloha_top_down("left", yaw=math.pi, device=ctx.device)
        from .score_tuning import mount
        mount(ctx)

        # Start recording with the grippers poised above their work. Settle
        # both arms with their normal servo and the pick already mounted.
        ready = [
            (arm, ORIGIN + [-STRING_X-0.014, -HOLE_Y+0.017, 0.185], pick_neutral, 0.016),
            (ctx.servo.right, ORIGIN + PEG + [0,0,0.110],
             aloha_top_down("right", yaw=-math.pi/2, device=ctx.device), 0.030),
        ]
        poise_ready(ctx, ready, steps=105, symmetric_jaws=False)

        ctx.plucks = []
        ctx.wrist_angle = 0.0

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
                relative_poses=relative_pose(links[:, body_id], links[:, button_id]) if enable else None,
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

        def sense(c):
            measured = uk.data.joint_pos.torch
            if c.phase == "grip_both":
                for side in ("left", "right"):
                    if c.pair_forces.get("peg_" + side, 0.0) > 0.01:
                        c.pad_seen.add(side)
            # The worm gear holds its last loaded angle when the hand lets go.
            # During grip the bearing follows the measured shaft, with finite drag.
            if c.phase.startswith(("grip", "ready", "pluck", "turn")):
                uk.set_joint_position_target(measured.clone())

        ctx.on_post_physics = sense

        def listen_and_turn(c):
            if c.plucks:
                hz = c.plucks[-1]["f0_hz"]
                d_tension = (2 * SCALE) ** 2 * LINE_DENSITY * (c.target_hz**2 - hz**2)
                # A pluck supplies the pitch error, and the shaft encoder measures
                # the corresponding incremental rotation at the physical tuning peg.
                goal = c.plucks[-1]["shaft_rad"] + d_tension / TENSION_PER_RAD
                delta = goal - angle()
                within_band = abs(1200 * math.log2(hz / c.target_hz)) < 0.6
                if (within_band and c.gear_parked) or abs(delta) < 0.025:
                    disengage(c)
                    c.turn_stop = None
                    return
                brake(c, False)
                c.turn_stop = (goal, math.copysign(1., delta))
                c.wrist_angle = float(np.clip(c.wrist_angle + 1.1 * delta, -2.42, 2.42))

        def tuner_rot(c):
            return rot_euler(c.wrist_angle, 0, 0, device=c.device) @ tuner_neutral

        tuner_neutral = aloha_top_down("right", yaw=-math.pi / 2, device=ctx.device)
        pick_rot = pick_neutral
        peg = ORIGIN + PEG
        rear = peg + [0.0, 0.014, 0.068]
        start = ORIGIN + [-STRING_X-0.014, -HOLE_Y+0.017, 0.081]
        finish = ORIGIN + [-STRING_X+0.004, -HOLE_Y+0.017, 0.081]

        def wp(name, tuner_pos, tuner_gap, pick_pos, pick_gap, **kw):
            return BimanualWaypoint(name, pick_pos, pick_rot, pick_gap, tuner_pos, tuner_rot, tuner_gap, symmetric_jaws=False, **kw)

        w = [
            wp("approach", rear, 0.030, start + [0, 0, 0.09], 0.009, max_steps=58),
            wp("align_grips", peg, 0.023, start + [0, 0, 0.05], 0.009, tol=0.005, dwell=4, max_steps=62),
            wp("grip_both", peg, 0.0042, start + [0, 0, 0.03], 0.009, tol=0.005, dwell=14, max_steps=26),
            wp("ready_pluck", peg, 0.0042, start, 0.009, tol=0.005, dwell=5, max_steps=48),
        ]

        def choose_strokes(c):
            if not c.plucks or c.plucks[-1]["f0_hz"] >= c.target_hz:
                return
            # Keep the loaded contact while taking up slack. Regulate the shaft
            # relative to the measured mounting angle on each subsequent pluck.
            seq = []
            for j in range(1,4):
                end = finish if j%2 else start
                across = start if j%2 else finish
                def couple_and_turn(ctx):
                    if not ctx.clutched and len(ctx.pad_seen)==2:
                        tuner = ctx.servo.right
                        hand = tuner.robot.data.body_link_pose_w.torch[:,tuner.hand_id]
                        button = uk.data.body_link_pose_w.torch[:,button_id]
                        bank.set_enabled("peg_clutch",True,relative_poses=relative_pose(hand,button))
                        ctx.clutched=True
                        ctx.clutch_strokes+=1
                    listen_and_turn(ctx)
                seq.extend([
                    wp(f"turn_{j}",peg,.0035,end,.009,on_enter=couple_and_turn,
                       ori_weight=.72,ori_tol=.045,dwell=10,max_steps=60),
                    wp(f"pluck_{j+1}",peg,.0035,across,.009,tol=.005,dwell=9,max_steps=37,speed=.008)
                ])
            w[5:-2] = seq

        for i in range(4):
            end = finish if i % 2 == 0 else start
            w.append(
                wp(
                    f"pluck_{i + 1}",
                    peg,
                    0.0042,
                    end,
                    0.009,
                    tol=0.005,
                    dwell=9,
                    max_steps=37,
                    speed=0.008,
                    on_exit=choose_strokes if i == 0 else None,
                )
            )
            if i < 3:
                w.append(
                    wp(
                        f"turn_{i + 1}",
                        peg,
                        0.0042,
                        end,
                        0.009,
                        on_enter=listen_and_turn,
                        ori_tol=0.06,
                        ori_weight=0.72,
                        dwell=12,
                        max_steps=60,
                        speed=0.009,
                    )
                )
        w.extend(
            [
                wp("release_peg", peg, 0.030, start + [0, 0, 0.055], 0.009, on_enter=disengage, max_steps=45, dwell=6),
                wp("retract", rear, 0.030, start + [0, 0, 0.075], 0.009, max_steps=35),
            ]
        )
        return BimanualWaypointController(w)

    def check(c):
        plucks = c.plucks
        cents = _pitch_error(plucks, c.target_hz)
        moved = abs(plucks[-1]["shaft_rad"] - plucks[0]["shaft_rad"]) if len(plucks) > 1 else 0.0
        rest_error = abs(1200 * math.log2(c.bearing_hz / c.target_hz))
        return bool(
            c.retracted and len(plucks) >= 3
            and cents is not None and cents < 1
            and rest_error < 1 and moved > 0.15
            and min(c.frame_margin.values()) >= 40.0
        ), {
            "minimum_image_margin_px": {k: round(v,2) for k,v in c.frame_margin.items()},
            "released_pitch_hz": round(c.bearing_hz, 4),
            "tightening_regrasps": c.clutch_strokes,
            "released_error_cents": round(rest_error, 3),
            "target_hz": round(c.target_hz, 3),
            "initial_cents": round(c.initial_cents, 2),
            "plucks": plucks,
            "final_error_cents": None if cents is None else round(cents, 2),
            "measured_shaft_travel_deg": round(math.degrees(moved), 2),
        }

    from .score_tuning import Tuning

    task = BenchTaskDef(
        task_id="aud_05_bimanual_ukulele_tuning",
        modality="audio",
        robot_mode="aloha_bimanual",
        title_en="Bimanual tuning of the A string on a single-string soprano ukulele",
        title_zh="双臂尤克里里听音调弦",
        duration_s=22.0,
        tactile_gripper=False,
        build_entities=entities,
        sample_episode=sample,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="wood_hard_1",
            mechanism="impact",
            mass_kg=0.36,
            cavity_pitch_hz=(340.0, 520.0),
            prompt="The white nylon A string rings after each plectrum stroke on a soprano ukulele. Its pitch converges as the opposite hand turns the single geared button.",
        ),
        contact_pairs=[
            ("pick_" + jaw, ("aloha_" + jaw + "_finger_grip_pad_col",), ("/SoftGripPick/Collision/col_grip",))
            for jaw in ("left", "right")
        ]
        + [
            (
                "peg_" + jaw,
                ("aloha_" + jaw + "_finger_grip_pad_col",),
                ("/SingleStringUkulele/Button/Collision/grip_faces",),
            )
            for jaw in ("left", "right")
        ],
        use_task_camera_for_aloha=True,
        camera_eye=(1.075, -0.012, 0.770),
        camera_lookat=(0.455, -0.015, 0.109),
        camera_fov=49.0,
        video_width=640,
        video_height=640,
    )
    task.weld_bank = bank
    task._audio_tracker = Tuning
    return task
