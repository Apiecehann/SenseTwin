"""A real arm, knife, board and eight connected fruit pieces (docs/02-tasks §14)."""

from sensetwin.assets.cache import cache_root
from sensetwin.sim.backends import AssetBaseCfg, CollisionPropertiesCfg, CuboidCfg, MassPropertiesCfg, ObservationGroupCfg, ObservationTermCfg, PreviewSurfaceCfg, RigidBodyPropertiesCfg, RigidObjectCfg, TerminationTermCfg, UsdFileCfg, configclass, warp_mdp
from sensetwin.robots.profiles import robot_profile
from sensetwin.envs.appearance import AppearanceCfg
from sensetwin.envs.bulb.cfg import RewardsCfg, RobotObsCfg
from sensetwin.envs.cfg import CameraObsCfg, EpisodeCfg, ManipulationTaskCfg, TaskMetaCfg
from sensetwin.envs.fruit.geometry import CENTROIDS, FOOD_CENTER, FOOD_QUAT, KNIFE_QUAT, KNIFE_ROOT
from sensetwin.envs.fruit.mdp import fruit_state, fruit_success
from sensetwin.envs.kit import TaskSceneCfg

ROOT = cache_root() / "embodied_fruit/robobench/suites/cutting/assets"


def piece_cfg(index):
    x, y, z = CENTROIDS[index]
    p = (FOOD_CENTER[0] + x, FOOD_CENTER[1] - z, FOOD_CENTER[2] + y)
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Piece_{index}",
        spawn=UsdFileCfg(
            usd_path=str(ROOT / f"banana/piece_{index}.usd"),
            mass_props=MassPropertiesCfg(density=900.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=p, rot=FOOD_QUAT),
    )


def rest_cfg(index, x, y, z, size):
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/KnifeRest_{index}",
        spawn=CuboidCfg(
            size=size,
            collision_props=CollisionPropertiesCfg(),
            visual_material=PreviewSurfaceCfg(
                diffuse_color=(0.25, 0.26, 0.28), metallic=0.8, roughness=0.3
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, z)),
    )


@configclass
class FruitSceneCfg(TaskSceneCfg):
    knife: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Knife",
        spawn=UsdFileCfg(
            usd_path=str(ROOT / "knife22r/piece_0.usd"),
            mass_props=MassPropertiesCfg(mass=0.18),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=KNIFE_ROOT, rot=KNIFE_QUAT),
    )
    piece_0: RigidObjectCfg = piece_cfg(0)
    piece_1: RigidObjectCfg = piece_cfg(1)
    piece_2: RigidObjectCfg = piece_cfg(2)
    piece_3: RigidObjectCfg = piece_cfg(3)
    piece_4: RigidObjectCfg = piece_cfg(4)
    piece_5: RigidObjectCfg = piece_cfg(5)
    piece_6: RigidObjectCfg = piece_cfg(6)
    piece_7: RigidObjectCfg = piece_cfg(7)
    board: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Board",
        spawn=CuboidCfg(
            size=(0.45, 0.28, 0.025),
            rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=CollisionPropertiesCfg(),
            visual_material=PreviewSurfaceCfg(
                diffuse_color=(0.30, 0.17, 0.065), roughness=0.65
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.50, 0.09, 0.0125)),
    )
    rest_0: AssetBaseCfg = rest_cfg("floor0", 0.48, -0.20, 0.015, (0.03, 0.06, 0.03))
    rest_1: AssetBaseCfg = rest_cfg(
        "floor1", 0.48, -0.06687543, 0.015, (0.03, 0.06, 0.03)
    )
    rail_0l: AssetBaseCfg = rest_cfg(
        "rail0l", 0.47045, -0.20, 0.0425, (0.0109, 0.06, 0.025)
    )
    rail_0r: AssetBaseCfg = rest_cfg(
        "rail0r", 0.48955, -0.20, 0.0425, (0.0109, 0.06, 0.025)
    )
    rail_1l: AssetBaseCfg = rest_cfg(
        "rail1l", 0.47045, -0.06687543, 0.0425, (0.0109, 0.06, 0.025)
    )
    rail_1r: AssetBaseCfg = rest_cfg(
        "rail1r", 0.48955, -0.06687543, 0.0425, (0.0109, 0.06, 0.025)
    )


@configclass
class FruitStateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=fruit_state)
    enable_corruption: bool = False


@configclass
class ObservationsCfg:
    policy: RobotObsCfg = RobotObsCfg()
    privileged: FruitStateCfg = FruitStateCfg()
    camera: CameraObsCfg | None = None


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=fruit_success)


@configclass
class SliceFruitCfg(ManipulationTaskCfg):
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-SliceFruit-Warp-v0",
        version="0.1.0",
        workflow="manager",
        description="Grasp the knife and separate a banana at seven physical slice planes.",
        tags=("cutting", "fruit"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    scene: FruitSceneCfg = FruitSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=300.0, success_hold_s=0.75)
    appearance: AppearanceCfg = AppearanceCfg()
    robot_settle_at_reset: bool = False
    grasp_ready_joint_pos: dict[str, float] | None = None
    grasp_approach: str = "top"
    grasp_closing_axis: str = "free"
    grasp_z_offset: float = 0.045
    gripper_closed_q: float = 0.0005
    grasp_press: float = 0.001
    goal_gap: float = 0.0
    place_z_offset: float = 0.0
    hydroelastic_grasp: bool = True
    hydroelastic_max_resolution: int = 128
    preserve_collision_meshes: tuple[str, ...] = ("*/Knife/Collision",)
    success_max_object_speed: float = 0.1
    plane_tolerance: float = 0.006
    flesh_radius: float = 0.025
    blade_alignment_deg: float = 15.0
    board_top: float = 0.025
    depth_past_center: float = 0.010
    food_settle_speed: float = 0.1
    press_vz_max: float = 0.02
    gripper_actuator: dict = {
        "franka_robotiq": {"stiffness": 50.0, "damping": 5.0, "effort_limit_sim": 2.5},
        "flexiv_robotiq": {"stiffness": 50.0, "damping": 5.0, "effort_limit_sim": 2.5},
        "franka_panda": {
            "stiffness": 10000.0,
            "damping": 200.0,
            "effort_limit_sim": 160.0,
        },
        "flexiv_panda": {
            "stiffness": 10000.0,
            "damping": 200.0,
            "effort_limit_sim": 160.0,
        },
    }
    contact_materials: dict = {
        "*/Piece_*/Collision": {"ke": 1500.0, "kd": 75.0, "priority": 1, "condim": 3},
        "*/Knife/Collision": {
            "ke": 250000.0,
            "kd": 320.0,
            "condim": 3,
            "mu_torsional": 0.0,
            "mu_rolling": 0.0,
        },
        "*/Knife/HandleGrip": {"ke": 250000.0, "kd": 320.0},
    }

    def __post_init__(self):
        super().__post_init__()
        if robot_profile(self.robot).gripper_kind == "robotiq":
            self.contact_materials = {
                **self.contact_materials,
                "*/left_pad/*": {
                    "point_contact": True,
                    "condim": 4,
                    "mu_torsional": 0.005,
                },
                "*/right_pad/*": {
                    "point_contact": True,
                    "condim": 4,
                    "mu_torsional": 0.005,
                },
            }
        self.sim.physics.solver_cfg.integrator = "implicitfast"
        self.sim.physics.solver_cfg.nconmax = 2048
        self.sim.physics.solver_cfg.njmax = 8192
        self.sim.physics.solver_cfg.iterations = 50
        self.sim.physics.solver_cfg.impratio = 10.0
        if self.grasp_ready_joint_pos is None:
            self.grasp_ready_joint_pos = robot_profile(self.robot).ready_pose()
