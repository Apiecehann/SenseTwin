from sensetwin.paths import REPO_ROOT
"""Physical bulb assembly and its observation contract (docs/02-tasks §14)."""

from pathlib import Path

from sensetwin.assets.cache import cache_root
from sensetwin.sim.backends import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, RigidObjectCfg, SceneEntityCfg, TerminationTermCfg, UsdFileCfg, configclass, warp_mdp
from sensetwin.robots.profiles import robot_profile
from sensetwin.envs.appearance import AppearanceCfg
from sensetwin.envs.bulb.mdp import thread_progress, threaded_success
from sensetwin.envs.cfg import CameraObsCfg, EpisodeCfg, ManipulationTaskCfg, TaskMetaCfg
from sensetwin.envs.kit import TaskSceneCfg
import sensetwin.envs.mdp.observations as obs
import sensetwin.envs.mdp.rewards as rewards

_ASSETS = cache_root() / "embodied_bulb/robobench/suites/assembly/assets/bulb"
_MDP = warp_mdp()


@configclass
class BulbSceneCfg(TaskSceneCfg):
    bulb: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Bulb",
        spawn=UsdFileCfg(usd_path=str(_ASSETS / "bulb.usd")),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.45, -0.16, -0.004)),
    )
    socket: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Socket",
        spawn=UsdFileCfg(
            usd_path=str(
                REPO_ROOT / "assets/wrappers/bulb_socket.usda"
            )
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.50, 0.13, 0.0)),
    )


@configclass
class RobotObsCfg(ObservationGroupCfg):
    joint_pos_rel = ObservationTermCfg(
        func=_MDP.joint_pos_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])},
    )
    joint_vel_rel = ObservationTermCfg(
        func=_MDP.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])},
    )
    gripper_joint_pos = ObservationTermCfg(func=obs.gripper_joint_pos)
    enable_corruption: bool = False


@configclass
class BulbObsCfg(ObservationGroupCfg):
    object_pos_in_base = ObservationTermCfg(func=obs.object_pos_in_base)
    object_quat_in_base = ObservationTermCfg(func=obs.object_quat_in_base)
    object_lin_vel = ObservationTermCfg(func=obs.object_lin_vel)
    goal_pos_in_base = ObservationTermCfg(
        func=obs.goal_pos_in_base, params={"goal_gap": 0.0}
    )
    gripper_open_ratio = ObservationTermCfg(
        func=obs.gripper_open_ratio, params={"closed_q": 0.017, "open_q": 0.04}
    )
    gripper_contact_forces = ObservationTermCfg(func=obs.gripper_contact_forces)
    thread_turn = ObservationTermCfg(func=thread_progress)
    enable_corruption: bool = False


@configclass
class ObservationsCfg:
    policy: RobotObsCfg = RobotObsCfg()
    privileged: BulbObsCfg = BulbObsCfg()
    camera: CameraObsCfg | None = None


@configclass
class RewardsCfg:
    reach = RewardTermCfg(
        func=rewards.reach_object_exp, weight=1.0, params={"std": 0.1}
    )
    success = RewardTermCfg(
        func=rewards.success_bonus, weight=2.0, params={"bonus": 1.0}
    )
    action_rate = RewardTermCfg(func=_MDP.action_rate_l2, weight=-0.001)


@configclass
class BulbTerminationsCfg:
    time_out = TerminationTermCfg(func=_MDP.time_out, time_out=True)
    success = TerminationTermCfg(func=threaded_success)


@configclass
class BulbCfg(ManipulationTaskCfg):
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-Bulb-Warp-v0",
        version="0.1.0",
        workflow="manager",
        description="Pick up a bulb and screw its real thread into a fixed socket.",
        tags=("assembly", "bulb"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    scene: BulbSceneCfg = BulbSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=480.0, success_hold_s=0.5)
    terminations: BulbTerminationsCfg = BulbTerminationsCfg()
    appearance: AppearanceCfg = AppearanceCfg()
    hydroelastic_grasp: bool = True
    hydroelastic_max_resolution: int = 192
    robot_settle_at_reset: bool = False
    grasp_approach: str = "top"
    grasp_closing_axis: str = "free"
    grasp_ready_joint_pos: dict[str, float] | None = None
    grasp_z_offset: float = 0.103
    grasp_press: float = 0.002
    gripper_closed_q: float = 0.017
    goal_gap: float = 0.0
    place_z_offset: float = 0.04
    preserve_collision_meshes: tuple[str, ...] = ("*/Bulb/thread", "*/Socket/nut")
    contact_materials: dict = {  # noqa: RUF012 - configclass deep-copies defaults.
        "*/Bulb/thread": {
            "ke": 250000.0,
            "kd": 100.0,
            "priority": 1,
            "condim": 3,
            "mu": 0.01,
            "mu_torsional": 0.0,
            "mu_rolling": 0.0,
            "point_contact": True,
        },
        "*/Socket/nut": {
            "ke": 250000.0,
            "kd": 100.0,
            "priority": 1,
            "condim": 3,
            "mu": 0.75,
            "mu_torsional": 0.0,
            "mu_rolling": 0.0,
            "point_contact": True,
        },
    }
    seat_z: float = 0.027
    align_xy: float = 0.015
    align_axis_deg: float = 12.0
    minimum_thread_turn: float = 6.283185307179586
    success_max_object_speed: float = 0.03
    success_max_angular_speed: float = 0.1

    def __post_init__(self):
        super().__post_init__()
        if robot_profile(self.robot).gripper_kind == "robotiq":
            self.contact_materials = {
                **self.contact_materials,
                "*/left_pad/*": {"condim": 4, "mu_torsional": 0.005},
                "*/right_pad/*": {"condim": 4, "mu_torsional": 0.005},
            }
        self.sim.physics.solver_cfg.integrator = "implicitfast"
        self.sim.physics.solver_cfg.iterations = 50
        self.sim.physics.solver_cfg.impratio = 10.0
        self.sim.physics.solver_cfg.nconmax = 2048
        self.sim.physics.solver_cfg.njmax = 8192
        if self.grasp_ready_joint_pos is None:
            self.grasp_ready_joint_pos = robot_profile(self.robot).ready_pose(
                self.grasp_approach
            )
