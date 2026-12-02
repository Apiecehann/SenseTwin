"""Franka/table scenes for physical audio interactions (docs/02-tasks §17)."""

from sensetwin.sim.backends import AssetBaseCfg, ColouredCuboidCfg, CollisionPropertiesCfg, MassPropertiesCfg, RigidBodyPropertiesCfg, RigidObjectCfg, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, configclass, warp_mdp
from sensetwin.robots.profiles import robot_profile
from sensetwin.envs.bulb.cfg import RobotObsCfg, RewardsCfg
from sensetwin.envs.cfg import CameraObsCfg, EpisodeCfg, ManipulationTaskCfg, TaskMetaCfg
from sensetwin.envs.kit import TaskSceneCfg, contact_material
from sensetwin.envs.audio_physical.mdp import audio_state, audio_success


def box(name, size, mass, position, color):
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=ColouredCuboidCfg(
            size=size,
            rigid_props=RigidBodyPropertiesCfg(),
            collision_props=CollisionPropertiesCfg(),
            mass_props=MassPropertiesCfg(mass=mass),
            physics_material=contact_material(1.0),
            display_color=color,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
    )


@configclass
class AudioSceneCfg(TaskSceneCfg):
    specimen: RigidObjectCfg = box(
        "AudioSpecimen",
        (0.06, 0.06, 0.06),
        0.15,
        (0.45, -0.17, 0.03),
        (0.85, 0.35, 0.12),
    )
    support: RigidObjectCfg = box(
        "AudioSupport", (0.28, 0.28, 0.02), 5.0, (0.50, 0.10, 0.01), (0.18, 0.42, 0.62)
    )


@configclass
class StateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=audio_state)
    enable_corruption: bool = False


@configclass
class ObservationsCfg:
    policy: RobotObsCfg = RobotObsCfg()
    privileged: StateCfg = StateCfg()
    camera: CameraObsCfg | None = None


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=audio_success)


@configclass
class AudioPhysicalCfg(ManipulationTaskCfg):
    interaction: str = "tap"
    scene: AudioSceneCfg = AudioSceneCfg(
        num_envs=1,
        env_spacing=2.5,
        replicate_physics=True,
        clone_in_fabric=False,
    )
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=45.0, success_hold_s=0.5)
    robot_settle_at_reset: bool = False
    grasp_approach: str = "top"
    grasp_closing_axis: str = "object"
    grasp_ready_joint_pos: dict | None = None
    grasp_z_offset: float = 0.05373
    gripper_closed_q: float = 0.028
    grasp_press: float = 0.002
    goal_gap: float = 0.0
    place_z_offset: float = 0.04
    success_max_object_speed: float = 0.025
    contact_ke: float = 250000.0
    contact_kd: float = 320.0
    hydroelastic_grasp: bool = True
    contact_condim: int = 6
    surface_friction: float = 0.35
    specimen_half_size: float = 0.03
    support_half_height: float = 0.01
    contact_tolerance: float = 0.004
    minimum_lift: float = 0.07
    minimum_slide: float = 0.08
    required_impacts: int = 3
    withdrawal_height: float = 0.035
    press_depth: float = 0.001
    surface_relief: float = 0.002

    def __post_init__(self):
        self.meta = TaskMetaCfg(
            task_id=f"OSL-Audio{self.interaction.title()}-Warp-v0",
            version="0.1.0",
            workflow="manager",
            description=f"Robot {self.interaction} interaction for physical audio research.",
            tags=("audio", "physical", self.interaction),
            requires=("newton.mjwarp", "env.warp.manager"),
        )
        super().__post_init__()
        if self.grasp_ready_joint_pos is None:
            self.grasp_ready_joint_pos = robot_profile(self.robot).ready_pose()
        self.contact_materials = {
            **self.contact_materials,
            "*/AudioSupport/*": {
                "priority": 2,
                "mu": self.surface_friction,
                "condim": 3,
                "point_contact": True,
                "mu_torsional": 0.0,
                "mu_rolling": 0.0,
            },
        }
        if self.interaction == "scrape":
            # Static ridges are a surface texture, never an actuator.
            for index in range(11):
                setattr(
                    self.scene,
                    f"ridge_{index}",
                    AssetBaseCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/AudioRidge_{index}",
                        spawn=ColouredCuboidCfg(
                            size=(0.24, 0.003, self.surface_relief),
                            collision_props=CollisionPropertiesCfg(),
                            physics_material=contact_material(self.surface_friction),
                            display_color=(0.35, 0.48, 0.55),
                        ),
                        init_state=AssetBaseCfg.InitialStateCfg(
                            pos=(0.50, 0.015 + index * 0.016, 0.02 + self.surface_relief / 2)
                        ),
                    ),
                )


@configclass
class TapCfg(AudioPhysicalCfg):
    interaction: str = "tap"


@configclass
class PlaceCfg(AudioPhysicalCfg):
    interaction: str = "place"


@configclass
class SlideCfg(AudioPhysicalCfg):
    interaction: str = "slide"


@configclass
class ScrapeCfg(AudioPhysicalCfg):
    interaction: str = "scrape"
    press_depth: float = 0.0003
