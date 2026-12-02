from sensetwin.paths import REPO_ROOT
"""Round peg and actual hollow socket geometry (docs/02-tasks §15)."""

from pathlib import Path
from sensetwin.sim.backends import ColouredCylinderCfg, CollisionPropertiesCfg, MassPropertiesCfg, RigidBodyPropertiesCfg, RigidObjectCfg, UsdFileCfg, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, configclass, warp_mdp
from sensetwin.envs.bulb.cfg import RobotObsCfg, RewardsCfg
from sensetwin.envs.cfg import CameraObsCfg, EpisodeCfg, ManipulationTaskCfg, TaskMetaCfg
from sensetwin.envs.kit import TaskSceneCfg, contact_material
from sensetwin.envs.peg.mdp import peg_state, peg_success
from sensetwin.robots.profiles import robot_profile


@configclass
class PegSceneCfg(TaskSceneCfg):
    peg: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Peg",
        spawn=ColouredCylinderCfg(
            radius=0.01,
            height=0.08,
            rigid_props=RigidBodyPropertiesCfg(),
            collision_props=CollisionPropertiesCfg(),
            mass_props=MassPropertiesCfg(mass=0.05),
            physics_material=contact_material(0.7),
            display_color=(0.88, 0.48, 0.08),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.45, -0.15, 0.04)),
    )
    socket: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/PegSocket",
        spawn=UsdFileCfg(
            usd_path=str(
                REPO_ROOT / "assets/wrappers/peg_socket.usda"
            )
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.10, 0.0)),
    )


@configclass
class StateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=peg_state)
    enable_corruption: bool = False


@configclass
class ObservationsCfg:
    policy: RobotObsCfg = RobotObsCfg()
    privileged: StateCfg = StateCfg()
    camera: CameraObsCfg | None = None


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=peg_success)


@configclass
class PegCfg(ManipulationTaskCfg):
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-PegInsert-Warp-v0",
        version="0.1.0",
        workflow="manager",
        description="Pick up a cylindrical peg and insert it into a hollow fixed socket.",
        tags=("physical", "insertion"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    scene: PegSceneCfg = PegSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=45.0, success_hold_s=0.75)
    robot_settle_at_reset: bool = False
    grasp_approach: str = "top"
    grasp_closing_axis: str = "free"
    grasp_ready_joint_pos: dict | None = None
    grasp_z_offset: float = 0.055
    gripper_closed_q: float = 0.008
    grasp_press: float = 0.001
    goal_gap: float = 0.0
    place_z_offset: float = 0.10
    success_max_object_speed: float = 0.01
    contact_ke: float = 250000.0
    contact_kd: float = 150.0
    hydroelastic_grasp: bool = True
    hydroelastic_max_resolution: int = 96
    preserve_collision_meshes: tuple = ("*/PegSocket/ring",)
    contact_materials: dict = {
        "*/PegSocket/*": {
            "priority": 2,
            "mu": 0.3,
            "condim": 3,
            "point_contact": True,
            "mu_torsional": 0.0,
            "mu_rolling": 0.0,
        }
    }
    hole_radius: float = 0.0125
    peg_radius: float = 0.01
    peg_half_length: float = 0.04
    seat_z: float = 0.05
    depth_tolerance: float = 0.003
    release_clearance: float = 0.13
    align_xy: float = 0.0015
    align_axis_deg: float = 3.0

    def __post_init__(self):
        super().__post_init__()
        if self.grasp_ready_joint_pos is None:
            self.grasp_ready_joint_pos = robot_profile(self.robot).ready_pose()
