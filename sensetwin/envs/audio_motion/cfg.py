"""Robot-operated rigid audio motion scenes (docs/envs/README.md)."""

import math
from sensetwin.sim.backends import configclass, SphereCfg, UsdPhysicsRigidBodyCfg, MassCfg, UsdPhysicsCollisionCfg, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, warp_mdp
from sensetwin.envs.audio_physical.cfg import AudioPhysicalCfg, AudioSceneCfg, ObservationsCfg, box
from sensetwin.envs.cfg import TaskMetaCfg, EpisodeCfg
from sensetwin.envs.kit import contact_material
from sensetwin.envs.audio_motion.mdp import motion_state, motion_success


@configclass
class StateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=motion_state)
    enable_corruption: bool = False


@configclass
class MotionObsCfg(ObservationsCfg):
    privileged: StateCfg = StateCfg()


@configclass
class DoneCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=motion_success)


@configclass
class MotionCfg(AudioPhysicalCfg):
    scene: AudioSceneCfg = AudioSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: MotionObsCfg = MotionObsCfg()
    terminations: DoneCfg = DoneCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=45.0, success_hold_s=0.3)

    def __post_init__(self):
        super().__post_init__()
        name = "".join(word.title() for word in self.interaction.split("_"))
        self.meta = TaskMetaCfg(
            task_id=f"OSL-Audio{name}-Warp-v0",
            version="0.2.0" if self.interaction in ("roll", "roll_ramp") else "0.1.0",
            workflow="manager",
            description=f"Robot-operated {self.interaction}.",
            tags=("audio", self.interaction),
            requires=("newton.mjwarp", "env.warp.manager"),
        )
        if self.interaction in ("roll", "roll_ramp", "bounce"):
            self.scene.specimen.spawn = SphereCfg(
                radius=0.03,
                rigid_props=UsdPhysicsRigidBodyCfg(),
                collision_props=UsdPhysicsCollisionCfg(),
                mass_props=MassCfg(mass=0.10),
                physics_material=contact_material(0.45),
            )
            self.contact_materials["*/AudioSpecimen/*"] = dict(
                priority=3,
                mu=0.45,
                condim=3,
                point_contact=True,
                mu_torsional=0.0,
                mu_rolling=0.0,
                ke=250000.0,
                kd=5.0,
            )
        if self.interaction == "roll":
            self.hydroelastic_grasp = False
            self.gripper_closed_q = 0.0
            self.scene.support = box(
                "AudioSupport",
                (0.36, 0.44, 0.01),
                10.0,
                (0.5, 0.0, 0.005),
                (0.18, 0.4, 0.6),
            )
            self.contact_materials["*/AudioSpecimen/*"].update(
                condim=6, mu_rolling=0.001
            )
        if self.interaction == "roll_ramp":
            self.scene.support = box(
                "AudioSupport",
                (0.22, 0.30, 0.012),
                10.0,
                (0.5, 0.08, 0.065),
                (0.18, 0.4, 0.6),
            )
            self.scene.support.init_state.rot = (
                -math.sin(math.radians(10)),
                0.0,
                0.0,
                math.cos(math.radians(10)),
            )
            self.scene.support.spawn.rigid_props.kinematic_enabled = True
        if self.interaction == "collide":
            self.hydroelastic_grasp = False
            self.contact_condim = 3
            self.gripper_closed_q = 0.0
            self.scene.specimen = box(
                "AudioSpecimen",
                (0.06, 0.06, 0.04),
                0.15,
                (0.5, -0.14, 0.02),
                (0.8, 0.3, 0.1),
            )
            self.scene.support = box(
                "AudioSupport",
                (0.05, 0.05, 0.04),
                0.08,
                (0.5, 0.015, 0.02),
                (0.1, 0.45, 0.7),
            )
            self.contact_materials["*/AudioSpecimen/*"] = dict(
                priority=3,
                mu=0.35,
                condim=3,
                point_contact=True,
                mu_torsional=0.0,
                mu_rolling=0.0,
            )


@configclass
class CollideCfg(MotionCfg):
    interaction: str = "collide"

    def __post_init__(self):
        super().__post_init__()
        self.meta.forbidden_sensor_kinds = ("tactile",)


@configclass
class RollCfg(MotionCfg):
    interaction: str = "roll"


@configclass
class RollRampCfg(MotionCfg):
    interaction: str = "roll_ramp"


@configclass
class BounceCfg(MotionCfg):
    interaction: str = "bounce"


@configclass
class SpinCfg(MotionCfg):
    interaction: str = "spin"
