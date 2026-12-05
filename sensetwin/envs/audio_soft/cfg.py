"""Deformable specimens in the shared Franka scene (tasks §17.5)."""

from sensetwin.sim.backends import configclass, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, warp_mdp, AssetBaseCfg, ColouredCuboidCfg, UsdPhysicsCollisionCfg
from sensetwin.sensors.tactile.backends.newton_audio_soft import CLIP_MODES
from sensetwin.envs.audio_physical.cfg import AudioPhysicalCfg, AudioSceneCfg, ObservationsCfg, box
from sensetwin.envs.cfg import TaskMetaCfg, EpisodeCfg
from sensetwin.envs.audio_soft.mdp import soft_state, soft_success, soft_failure


@configclass
class StateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=soft_state)
    enable_corruption: bool = False


@configclass
class SoftObsCfg(ObservationsCfg):
    privileged: StateCfg = StateCfg()


@configclass
class DoneCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=soft_success)
    failure = TerminationTermCfg(func=soft_failure)


@configclass
class SoftCfg(AudioPhysicalCfg):
    scene: AudioSceneCfg = AudioSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: SoftObsCfg = SoftObsCfg()
    terminations: DoneCfg = DoneCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=60.0, success_hold_s=0.5)
    interaction: str = "soft_compress"

    def __post_init__(self):
        super().__post_init__()
        title = "".join(w.title() for w in self.interaction.split("_"))
        self.meta = TaskMetaCfg(
            task_id=f"OSL-Audio{title}-Warp-v0",
            version=(
                "0.4.0"
                if self.interaction == "latch"
                else (
                    "0.3.0"
                    if self.interaction
                    in ("soft_twist", "sheet_rub", "sheet_drag", "sheet_crumple")
                    else "0.2.0"
                )
            ),
            workflow="manager",
            description=f"Robot {self.interaction} with VBD material.",
            tags=("audio", "deformable", self.interaction),
            requires=("newton.mjwarp", "env.warp.manager"),
        )
        self.scene.support = box(
            "AudioSupport",
            (0.36, 0.36, 0.02),
            10.0,
            (0.5, 0.08, 0.01),
            (0.18, 0.4, 0.6),
        )
        self.scene.support.spawn.rigid_props.kinematic_enabled = True
        if self.interaction in CLIP_MODES:
            self.scene.support.spawn.size = (0.36, 0.52, 0.02)
            self.scene.specimen = box(
                "AudioSpecimen",
                (0.06, 0.04, 0.04),
                0.12,
                (0.5, -0.13, 0.04),
                (0.85, 0.35, 0.12),
            )
            self.grasp_z_offset = 0.05373
            self.gripper_closed_q = 0.018
        if self.interaction == "wipe":
            self.scene.specimen.init_state.pos = (0.45, -0.17, 0.045)
        if self.interaction == "sheet_rub":
            for name, x in (("left", 0.42), ("right", 0.58)):
                setattr(
                    self.scene,
                    f"sheet_clamp_{name}",
                    AssetBaseCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/SheetClamp_{name}",
                        spawn=ColouredCuboidCfg(
                            size=(0.012, 0.236, 0.012),
                            collision_props=UsdPhysicsCollisionCfg(),
                            display_color=(0.35, 0.38, 0.4),
                        ),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=(x, 0.088, 0.026)),
                    ),
                )
        if self.interaction == "latch":
            for name, position, size in [
                ("clamp", (0.5, 0.13, 0.043), (0.06, 0.015, 0.046)),
                ("stop", (0.5, 0.04, 0.033), (0.06, 0.012, 0.026)),
            ]:
                setattr(
                    self.scene,
                    name,
                    AssetBaseCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/Latch_{name}",
                        spawn=ColouredCuboidCfg(
                            size=size,
                            collision_props=UsdPhysicsCollisionCfg(),
                            display_color=(0.35, 0.38, 0.4),
                        ),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=position),
                    ),
                )
        from sensetwin.sensors.tactile.backends.newton_audio_coupler import configure

        self.sim.physics = configure(
            self.sim.physics, iterations=48 if self.interaction == "latch" else 12
        )


@configclass
class WipeCfg(SoftCfg):
    interaction: str = "wipe"


@configclass
class SheetRubCfg(SoftCfg):
    interaction: str = "sheet_rub"


@configclass
class SheetFoldCfg(SoftCfg):
    interaction: str = "sheet_fold"


@configclass
class SheetCrumpleCfg(SoftCfg):
    interaction: str = "sheet_crumple"


@configclass
class SheetDragCfg(SoftCfg):
    interaction: str = "sheet_drag"


@configclass
class SoftCompressCfg(SoftCfg):
    interaction: str = "soft_compress"


@configclass
class SoftStretchCfg(SoftCfg):
    interaction: str = "soft_stretch"


@configclass
class SoftTwistCfg(SoftCfg):
    interaction: str = "soft_twist"


@configclass
class LatchCfg(SoftCfg):
    interaction: str = "latch"


@configclass
class PeelCfg(SoftCfg):
    interaction: str = "peel"


@configclass
class TearCfg(SoftCfg):
    interaction: str = "tear"
