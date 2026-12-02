from sensetwin.paths import REPO_ROOT
"""A passive plunger and fixed bench fixture (docs/02-tasks §15)."""

from pathlib import Path
from sensetwin.sim.backends import ArticulationCfg, ImplicitActuatorCfg, UsdFileCfg, ColouredCuboidCfg, CollisionPropertiesCfg, MassPropertiesCfg, RigidBodyPropertiesCfg, RigidObjectCfg, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, configclass, warp_mdp
from sensetwin.envs.bulb.cfg import RobotObsCfg, RewardsCfg
from sensetwin.envs.cfg import CameraObsCfg, EpisodeCfg, ManipulationTaskCfg, TaskMetaCfg
from sensetwin.envs.kit import TaskSceneCfg, contact_material
from sensetwin.envs.button.mdp import button_state, button_success
from sensetwin.robots.profiles import robot_profile


@configclass
class ButtonSceneCfg(TaskSceneCfg):
    fixture: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/ButtonFixture",
        spawn=ColouredCuboidCfg(
            size=(0.14, 0.14, 0.006),
            rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=CollisionPropertiesCfg(),
            mass_props=MassPropertiesCfg(mass=1.0),
            physics_material=contact_material(),
            display_color=(0.35, 0.4, 0.45),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0, 0.003)),
    )
    button: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Button",
        spawn=UsdFileCfg(
            usd_path=str(
                REPO_ROOT
                / "assets/wrappers/spring_button.usda"
            )
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.5, 0, 0), joint_pos={"spring": 0.0}, joint_vel={"spring": 0.0}
        ),
        actuators={
            "spring": ImplicitActuatorCfg(
                joint_names_expr=["spring"],
                stiffness=180.0,
                damping=2.0,
                effort_limit_sim=100.0,
            )
        },
    )


@configclass
class StateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=button_state)
    enable_corruption: bool = False


@configclass
class ObservationsCfg:
    policy: RobotObsCfg = RobotObsCfg()
    privileged: StateCfg = StateCfg()
    camera: CameraObsCfg | None = None


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=button_success)


@configclass
class ButtonCfg(ManipulationTaskCfg):
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-SpringButton-Warp-v0",
        version="0.1.0",
        workflow="manager",
        description="Depress a passive spring button, hold, release and observe return.",
        tags=("physical", "button"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    scene: ButtonSceneCfg = ButtonSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=20.0, success_hold_s=0.5)
    robot_settle_at_reset: bool = False
    grasp_approach: str = "top"
    grasp_closing_axis: str = "free"
    grasp_ready_joint_pos: dict | None = None
    grasp_z_offset: float = 0.04
    gripper_closed_q: float = 0.0
    goal_gap: float = 0.0
    place_z_offset: float = 0.0
    success_max_object_speed: float = 0.01
    contact_condim: int = 3
    contact_ke: float = 250000.0
    contact_kd: float = 100.0
    hydroelastic_grasp: bool = False
    press_depth: float = 0.012
    press_hold_s: float = 0.4
    return_tolerance: float = 0.002

    def __post_init__(self):
        super().__post_init__()
        if self.grasp_ready_joint_pos is None:
            self.grasp_ready_joint_pos = robot_profile(self.robot).ready_pose()
