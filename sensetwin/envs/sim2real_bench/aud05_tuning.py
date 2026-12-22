"""Configure the bimanual A05 task."""

import math
from functools import partial

from sensetwin.sim.backends import (
    ArticulationCfg,
    ImplicitActuatorCfg,
    UsdFileCfg,
)
from sensetwin.sim.backends.newton_materials import bind_materials
from sensetwin.sim.backends.newton_welds import Weld, WeldBank

from .aud05_instrument import (
    REST_Y,
    instrument,
    neck_rest,
    pick,
)
from .aud05_motion import controller
from .aud05_sensing import ORIGIN, PICK_REST, check
from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import (
    EpisodeSpec,
    pose7_from_xyzyaw,
    sample_arm_joint_noise,
)
from .task_kit import (
    rigid_cfg,
    yaw_quat,
)


def welds():
    palm = (
        "RobotLeft/Geometry/aloha_base_link/aloha_shoulder_link/"
        "aloha_upper_arm_link/aloha_upper_forearm_link/"
        "aloha_lower_forearm_link/aloha_wrist_link/aloha_gripper_link"
    )
    bank = WeldBank(
        [
            Weld("pick_grasp", palm, "SoftGripPick", False),
            Weld(
                "peg_clutch",
                palm.replace("RobotLeft", "RobotRight"),
                "SingleStringUkulele/Button",
                False,
            ),
            Weld(
                "gear_brake",
                "SingleStringUkulele/Soundbox",
                "SingleStringUkulele/Button",
                False,
            ),
        ],
        1,
    )

    return bank


def entities(bank):
    bank.bind()
    bind_materials(
        {
            "*/aloha_*_finger_grip_pad_col*": {"mu": 0.95, "condim": 4},
            "*/Button/Collision/grip_faces*": dict(
                ke=3e6, kd=200, priority=2, mu=0.95, condim=4
            ),
        }
    )
    uk = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/SingleStringUkulele",
        spawn=UsdFileCfg(usd_path=instrument()),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(ORIGIN), joint_pos={"WormShaft": 0.0}
        ),
        actuators={
            "passive_bearing": ImplicitActuatorCfg(
                joint_names_expr=["WormShaft"],
                stiffness=0.20,
                damping=0.0012,
                effort_limit_sim=0.065,
            )
        },
    )
    return {
        "ukulele": uk,
        "neck_rest": rigid_cfg(
            "BaiguoRest",
            neck_rest(),
            tuple(ORIGIN + [0, -REST_Y, 0]),
            yaw_quat(math.radians(48)),
            kinematic=True,
        ),
        "plectrum": rigid_cfg("SoftGripPick", pick(), PICK_REST),
    }


def sample(rng, variant_id, seed):
    hz = float(rng.uniform(388, 460))
    cents = float(rng.choice([-1, 1]) * rng.uniform(15, 23))
    return EpisodeSpec(
        seed=seed,
        variant_id=0,
        entity_poses={"plectrum": pose7_from_xyzyaw(*PICK_REST, 0)},
        robot_joint_noise=sample_arm_joint_noise(
            rng, "aloha_bimanual", scale_rad=0.012
        ),
        params={"target_hz": hz, "initial_cents": cents},
    )


def tuning():
    from .score_tuning import Tuning

    bank = welds()
    task = BenchTaskDef(
        task_id="aud_05_bimanual_ukulele_tuning",
        modality="audio",
        robot_mode="aloha_bimanual",
        title_en="Bimanual tuning of the A string on a single-string "
        "soprano ukulele",
        title_zh="双臂尤克里里听音调弦",
        duration_s=22.0,
        tactile_gripper=False,
        build_entities=partial(entities, bank),
        sample_episode=sample,
        controller_factory=partial(controller, bank=bank),
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="wood_hard_1",
            mechanism="impact",
            mass_kg=0.36,
            cavity_pitch_hz=(340.0, 520.0),
            prompt="The white nylon A string rings after each plectrum "
            "stroke on a soprano ukulele. Its pitch converges as the "
            "opposite hand turns the single geared button.",
        ),
        contact_pairs=[
            (
                "pick_" + jaw,
                ("aloha_" + jaw + "_finger_grip_pad_col",),
                ("/SoftGripPick/Collision/col_grip",),
            )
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
