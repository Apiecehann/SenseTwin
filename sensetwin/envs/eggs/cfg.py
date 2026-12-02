from sensetwin.paths import REPO_ROOT
"""Arm-based egg packing with a passive hinged lid (docs/02-tasks §14)."""

import math
from pathlib import Path

from sensetwin.assets.cache import cache_root
from sensetwin.sim.backends import ArticulationCfg, AssetBaseCfg, ImplicitActuatorCfg, MassPropertiesCfg, ObservationGroupCfg, ObservationTermCfg, RigidObjectCfg, TerminationTermCfg, UsdFileCfg, configclass, warp_mdp
from sensetwin.robots.profiles import robot_profile
from sensetwin.envs.appearance import AppearanceCfg
from sensetwin.envs.bulb.cfg import RewardsCfg, RobotObsCfg
from sensetwin.envs.cfg import CameraObsCfg, EpisodeCfg, ManipulationTaskCfg, TaskMetaCfg
from sensetwin.envs.eggs.mdp import egg_state, egg_success
from sensetwin.envs.kit import TaskSceneCfg

_ROOT = cache_root() / "embodied_eggs/robobench/suites/packing/assets/egg_carton"
LID_JOINT = "RevoluteJoint_4compartmenteggcartons_up"


def egg_cfg(index, position):
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Egg_{index}",
        spawn=UsdFileCfg(
            usd_path=str(_ROOT / "egg/main.usdc"),
            mass_props=MassPropertiesCfg(mass=0.055),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
    )


@configclass
class EggSceneCfg(TaskSceneCfg):
    staging: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/EggStaging",
        spawn=UsdFileCfg(
            usd_path=str(
                REPO_ROOT / "assets/wrappers/egg_staging.usda"
            )
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.50, -0.22, 0.0)),
    )
    egg_0: RigidObjectCfg = egg_cfg(0, (0.38, -0.22, 0.0347))
    egg_1: RigidObjectCfg = egg_cfg(1, (0.50, -0.22, 0.0347))
    egg_2: RigidObjectCfg = egg_cfg(2, (0.62, -0.22, 0.0347))
    carton: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/EggCarton",
        spawn=UsdFileCfg(
            usd_path=str(
                REPO_ROOT / "assets/wrappers/egg_carton.usda"
            )
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.50, 0.12, 0.0),
            joint_pos={LID_JOINT: math.radians(-135.0)},
            joint_vel={LID_JOINT: 0.0},
        ),
        actuators={
            "lid": ImplicitActuatorCfg(
                joint_names_expr=[LID_JOINT], stiffness=0.0, damping=0.05
            )
        },
    )


@configclass
class EggStateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=egg_state)
    enable_corruption: bool = False


@configclass
class ObservationsCfg:
    policy: RobotObsCfg = RobotObsCfg()
    privileged: EggStateCfg = EggStateCfg()
    camera: CameraObsCfg | None = None


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=egg_success)


@configclass
class EggCartonCfg(ManipulationTaskCfg):
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-EggCarton-Warp-v0",
        version="0.1.0",
        workflow="manager",
        description="Pack three upright eggs into distinct pockets and close the lid.",
        tags=("packing", "eggs"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    scene: EggSceneCfg = EggSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=90.0, success_hold_s=0.75)
    appearance: AppearanceCfg = AppearanceCfg()
    robot_settle_at_reset: bool = False
    grasp_ready_joint_pos: dict[str, float] | None = None
    grasp_approach: str = "top"
    grasp_closing_axis: str = "free"
    grasp_z_offset: float | None = None
    grasp_press: float = 0.001
    gripper_closed_q: float = 0.018
    goal_gap: float = 0.0
    place_z_offset: float = 0.050
    success_max_object_speed: float = 0.05
    contact_materials: dict = {  # noqa: RUF012 - configclass deep-copies defaults.
        "*/Egg_*/collision": {"point_contact": True},
    }
    hydroelastic_grasp: bool = True
    hydroelastic_max_resolution: int = 96
    preserve_collision_meshes: tuple[str, ...] = ("*/EggCarton/*",)
    cavity_centers: tuple = ((-0.03, -0.03), (-0.03, 0.03), (0.03, -0.03), (0.03, 0.03))
    seat_xy_tolerance: float = 0.021
    seat_z_range: tuple[float, float] = (0.015, 0.042)
    egg_tilt_max_deg: float = 50.0
    lid_closed_deg: float = 7.0
    lid_open_deg: float = -135.0
    lid_speed_max: float = 0.1

    def __post_init__(self):
        if self.grasp_z_offset is None:
            self.grasp_z_offset = (
                0.053 if robot_profile(self.robot).gripper_kind == "robotiq" else 0.045
            )
        super().__post_init__()
        self.sim.physics.solver_cfg.integrator = "implicitfast"
        self.sim.physics.solver_cfg.nconmax = 2048
        self.sim.physics.solver_cfg.njmax = 8192
        if self.grasp_ready_joint_pos is None:
            self.grasp_ready_joint_pos = robot_profile(self.robot).ready_pose()
