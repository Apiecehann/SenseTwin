"""Four threaded legs and a dynamic furniture top (docs/02-tasks §14)."""

from sensetwin.assets.cache import cache_root
from sensetwin.sim.backends import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, RigidObjectCfg, TerminationTermCfg, UsdFileCfg, configclass, warp_mdp
from sensetwin.robots.profiles import robot_profile
from sensetwin.envs.appearance import AppearanceCfg
from sensetwin.envs.bulb.cfg import RobotObsCfg
from sensetwin.envs.cfg import CameraObsCfg, EpisodeCfg, ManipulationTaskCfg, TaskMetaCfg
from sensetwin.envs.ikea.mdp import table_state, table_success
from sensetwin.envs.kit import TaskSceneCfg
from sensetwin.envs.mdp.rewards import success_bonus

ROOT = cache_root() / "embodied_table/robobench/suites/assembly/assets/ikea_table"


def leg_cfg(index, x, y):
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Leg_{index}",
        spawn=UsdFileCfg(usd_path=str(ROOT / "leg.usd")),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, 0.063)),
    )


@configclass
class TableSceneCfg(TaskSceneCfg):
    tabletop: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TableTop",
        spawn=UsdFileCfg(usd_path=str(ROOT / "table.usd")),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.45, 0.0, 0.052)),
    )
    leg_0: RigidObjectCfg = leg_cfg(0, 0.34, 0.09)
    leg_1: RigidObjectCfg = leg_cfg(1, 0.52, 0.09)
    leg_2: RigidObjectCfg = leg_cfg(2, 0.34, -0.09)
    leg_3: RigidObjectCfg = leg_cfg(3, 0.52, -0.09)


@configclass
class TableStateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=table_state)
    enable_corruption: bool = False


@configclass
class ObservationsCfg:
    policy: RobotObsCfg = RobotObsCfg()
    privileged: TableStateCfg = TableStateCfg()
    camera: CameraObsCfg | None = None


@configclass
class RewardsCfg:
    success = RewardTermCfg(func=success_bonus, weight=2.0, params={"bonus": 1.0})
    action_rate = RewardTermCfg(func=warp_mdp().action_rate_l2, weight=-0.001)


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=table_success)


@configclass
class IkeaTableCfg(ManipulationTaskCfg):
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-IkeaTable-Warp-v0",
        version="0.1.0",
        workflow="manager",
        description="Grasp and thread four legs onto distinct studs of an IKEA-style table.",
        tags=("assembly", "table"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    scene: TableSceneCfg = TableSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=1200.0, success_hold_s=0.75)
    appearance: AppearanceCfg = AppearanceCfg()
    robot_settle_at_reset: bool = False
    grasp_ready_joint_pos: dict[str, float] | None = None
    grasp_approach: str = "top"
    grasp_closing_axis: str = "free"
    grasp_z_offset: float = 0.314
    gripper_closed_q: float = 0.017
    grasp_press: float = 0.002
    goal_gap: float = 0.0
    place_z_offset: float = 0.055
    hydroelastic_grasp: bool = True
    hydroelastic_max_resolution: int = 192
    preserve_collision_meshes: tuple[str, ...] = (
        "*/TableTop/stud_*/*",
        "*/Leg_*/factory_nut_loose/*",
    )
    success_max_object_speed: float = 0.05
    gripper_actuator: dict = {
        "franka_robotiq": {"stiffness": 50.0, "damping": 5.0, "effort_limit_sim": 2.5},
        "flexiv_robotiq": {"stiffness": 50.0, "damping": 5.0, "effort_limit_sim": 2.5},
    }
    contact_materials: dict = {
        "*/TableTop/stud_*/bolt/factory_bolt_loose/collisions": {
            "ke": 250000.0,
            "kd": 100.0,
            "priority": 1,
            "condim": 3,
            "mu_torsional": 0.0,
            "mu_rolling": 0.0,
            "point_contact": True,
        },
        "*/Leg_*/factory_nut_loose/collisions": {
            "ke": 250000.0,
            "kd": 100.0,
            "priority": 1,
            "condim": 3,
            "mu_torsional": 0.0,
            "mu_rolling": 0.0,
            "point_contact": True,
        },
    }
    seat_z: float = 0.012
    align_xy: float = 0.02
    align_axis_deg: float = 10.0
    minimum_thread_turn: float = 1.0
    stud_slots: tuple = ((-0.25, 0.25), (0.25, 0.25), (-0.25, -0.25), (0.25, -0.25))

    def __post_init__(self):
        super().__post_init__()
        if robot_profile(self.robot).gripper_kind == "robotiq":
            self.contact_materials = {
                **self.contact_materials,
                "*/left_pad/*": {"point_contact": True},
                "*/right_pad/*": {"point_contact": True},
            }
        self.sim.physics.collision_cfg.sdf_hydroelastic_config.buffer_fraction = 0.25
        self.sim.physics.solver_cfg.iterations = 50
        self.sim.physics.solver_cfg.impratio = 10.0
        self.sim.physics.solver_cfg.nconmax = 2048
        self.sim.physics.solver_cfg.njmax = 8192
        if self.grasp_ready_joint_pos is None:
            self.grasp_ready_joint_pos = robot_profile(self.robot).ready_pose()
            if self.robot.startswith("franka"):
                jpref = "fr3_joint" if robot_profile(self.robot).arm_joints.startswith("fr3_") else "panda_joint"
                self.grasp_ready_joint_pos.update(
                    {
                        f"{jpref}2": -0.785,
                        f"{jpref}4": -2.356,
                        f"{jpref}6": 1.571,
                        f"{jpref}7": -1.2,
                    }
                )
