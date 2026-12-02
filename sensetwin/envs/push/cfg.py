"""Frictional block pushing configuration (docs/02-tasks §15)."""

from sensetwin.sim.backends import AssetBaseCfg, ColouredCuboidCfg, CollisionPropertiesCfg, MassPropertiesCfg, RigidBodyPropertiesCfg, RigidObjectCfg, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, configclass, warp_mdp
from sensetwin.envs.bulb.cfg import RobotObsCfg, RewardsCfg
from sensetwin.envs.cfg import CameraObsCfg, EpisodeCfg, ManipulationTaskCfg, TaskMetaCfg
from sensetwin.envs.kit import TaskSceneCfg, contact_material
from sensetwin.envs.push.mdp import push_state, push_success
from sensetwin.robots.profiles import robot_profile


@configclass
class PushSceneCfg(TaskSceneCfg):
    block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/PushBlock",
        spawn=ColouredCuboidCfg(
            size=(0.06, 0.06, 0.04),
            rigid_props=RigidBodyPropertiesCfg(),
            collision_props=CollisionPropertiesCfg(),
            mass_props=MassPropertiesCfg(mass=0.15),
            physics_material=contact_material(0.35),
            display_color=(0.9, 0.28, 0.07),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.48, -0.12, 0.02)),
    )
    goal: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PushGoal",
        spawn=ColouredCuboidCfg(
            size=(0.078, 0.078, 0.0004), display_color=(0.08, 0.65, 0.45)
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.48, 0.08, 0.0003)),
    )


@configclass
class StateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=push_state)
    enable_corruption: bool = False


@configclass
class ObservationsCfg:
    policy: RobotObsCfg = RobotObsCfg()
    privileged: StateCfg = StateCfg()
    camera: CameraObsCfg | None = None


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=push_success)


@configclass
class PushCfg(ManipulationTaskCfg):
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-PushBlock-Warp-v0",
        version="0.1.0",
        workflow="manager",
        description="Push a block into a target region, withdraw and let it settle.",
        tags=("physical", "push"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    scene: PushSceneCfg = PushSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=25.0, success_hold_s=0.5)
    robot_settle_at_reset: bool = False
    grasp_approach: str = "top"
    grasp_closing_axis: str = "free"
    grasp_ready_joint_pos: dict | None = None
    grasp_z_offset: float = 0.04
    gripper_closed_q: float = 0.0
    goal_gap: float = 0.0
    place_z_offset: float = 0.0
    friction: float = 0.35
    block_mass: float = 0.15
    goal_xy: tuple = (0.48, 0.08)
    goal_tolerance: float = 0.008
    yaw_tolerance_deg: float = 8.0
    success_max_object_speed: float = 0.02
    contact_condim: int = 3
    contact_ke: float = 250000.0
    contact_kd: float = 320.0
    hydroelastic_grasp: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.scene.goal.init_state.pos = (*self.goal_xy, 0.0003)
        self.scene.block.spawn.mass_props.mass = self.block_mass
        self.scene.block.spawn.physics_material = contact_material(self.friction)
        self.contact_materials = {
            **self.contact_materials,
            "*/PushBlock/*": {
                "priority": 2,
                "mu": self.friction,
                "condim": 3,
                "mu_torsional": 0.0,
                "mu_rolling": 0.0,
            },
        }
        if self.grasp_ready_joint_pos is None:
            self.grasp_ready_joint_pos = robot_profile(self.robot).ready_pose()
