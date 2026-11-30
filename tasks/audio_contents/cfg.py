"""Shared robot scene, open containers, free beads or implicit MPM liquid."""

from pathlib import Path
from deps import (
    configclass,
    RigidObjectCfg,
    UsdFileCfg,
    RigidBodyPropertiesCfg,
    MassPropertiesCfg,
    SphereCfg,
    CollisionPropertiesCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    TerminationTermCfg,
    warp_mdp,
    AssetBaseCfg,
    ColouredCuboidCfg,
)
from tasks.audio_physical.cfg import (
    AudioPhysicalCfg,
    AudioSceneCfg,
    ObservationsCfg,
    box,
)
from tasks.cfg import TaskMetaCfg, EpisodeCfg
from tasks.kit import contact_material
from tasks.audio_contents.mdp import contents_state, contents_success
from tasks.audio_contents.geometry import funnel_panels

ROOT = Path(__file__).resolve().parents[2] / "assets/wrappers"


def vessel(name, asset, position, fixed=False):
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=UsdFileCfg(
            usd_path=str(ROOT / f"audio_{asset}.usda"),
            rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=fixed),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
    )


@configclass
class StateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=contents_state)
    enable_corruption: bool = False


@configclass
class ContentsObsCfg(ObservationsCfg):
    privileged: StateCfg = StateCfg()


@configclass
class DoneCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=contents_success)


@configclass
class ContentsCfg(AudioPhysicalCfg):
    interaction: str = "pour"
    scene: AudioSceneCfg = AudioSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: ContentsObsCfg = ContentsObsCfg()
    terminations: DoneCfg = DoneCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=60.0, success_hold_s=0.5)
    grasp_z_offset: float = 0.04
    side_grasp_height: float = 0.015
    side_grasp_pitch_deg: float = 45.0
    pour_angle_sign: float = -1.0

    def __post_init__(self):
        super().__post_init__()
        title = "".join(w.title() for w in self.interaction.split("_"))
        self.meta = TaskMetaCfg(
            task_id=f"OSL-Audio{title}-Warp-v0",
            version=(
                "0.4.0"
                if self.interaction in ("shake", "granular_pour")
                else "0.2.0" if self.interaction in ("stir", "fill") else "0.1.0"
            ),
            workflow="manager",
            description=f"Robot {self.interaction} with physical vessel contents.",
            tags=("audio", "contents", self.interaction),
            requires=("newton.mjwarp", "env.warp.manager"),
        )
        self.scene.specimen = vessel("AudioSpecimen", "cup", (0.45, -0.17, 0.045))
        self.scene.support = vessel("AudioSupport", "basin", (0.5, 0.1, 0.044), True)
        if self.interaction in ("pour", "fill"):
            self.grasp_approach = "side"
            # Side mode pins the jaws to world X; object-face selection can
            # project Y into an oblique axis and stack one jaw above the other.
            self.grasp_closing_axis = "free"
            self.pour_angle_sign = 1.0
        if self.interaction == "fill":
            self.scene.specimen.init_state.pos = (0.45, -0.27, 0.045)
        if self.interaction == "stir":
            self.scene.specimen = box(
                "AudioSpecimen",
                (0.035, 0.035, 0.14),
                0.12,
                (0.45, -0.17, 0.07),
                (0.75, 0.48, 0.18),
            )
            self.gripper_closed_q = 0.015
            self.grasp_z_offset = 0.09
        if self.interaction in ("shake", "granular_pour"):
            # Dense bead contacts can exhaust the arm scene's 15 iterations.
            # Keep its convergence tolerance and permit further Newton steps.
            self.sim.physics.solver_cfg.iterations = 50
            for i in range(27):
                p = (
                    0.45 + (i % 3 - 1) * 0.014,
                    -0.17 + ((i // 3) % 3 - 1) * 0.014,
                    0.018 + (i // 9) * 0.014,
                )
                setattr(
                    self.scene,
                    f"bead_{i:02d}",
                    RigidObjectCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/AudioBead_{i:02d}",
                        spawn=SphereCfg(
                            radius=0.005,
                            rigid_props=RigidBodyPropertiesCfg(),
                            collision_props=CollisionPropertiesCfg(),
                            mass_props=MassPropertiesCfg(mass=0.001),
                            physics_material=contact_material(0.25),
                        ),
                        init_state=RigidObjectCfg.InitialStateCfg(pos=p),
                    ),
                )
            self.contact_materials["*/AudioBead*/*"] = dict(
                priority=3,
                mu=0.25,
                condim=3,
                point_contact=True,
            )
            if self.interaction == "granular_pour":
                # Resolve the thin receiver's impact before a bead crosses its
                # floor. These are MJCF-default contact gains, not force-space
                # spring constants scaled by the bead's mass.
                self.contact_materials["*/AudioSupport/*"].update(
                    priority=4, ke=250000.0, kd=1000.0
                )
        if self.interaction == "fill":
            for i, (center, half, rotation) in enumerate(funnel_panels()):
                setattr(
                    self.scene,
                    f"funnel_{i}",
                    AssetBaseCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/Funnel_{i}",
                        spawn=ColouredCuboidCfg(
                            size=tuple(2 * h for h in half),
                            collision_props=CollisionPropertiesCfg(),
                            display_color=(0.5, 0.55, 0.58),
                        ),
                        init_state=AssetBaseCfg.InitialStateCfg(
                            pos=center, rot=rotation
                        ),
                    ),
                )


@configclass
class PourCfg(ContentsCfg):
    interaction: str = "pour"


@configclass
class FillCfg(ContentsCfg):
    interaction: str = "fill"


@configclass
class StirCfg(ContentsCfg):
    interaction: str = "stir"


@configclass
class SloshCfg(ContentsCfg):
    interaction: str = "slosh"


@configclass
class ShakeCfg(ContentsCfg):
    interaction: str = "shake"


@configclass
class GranularPourCfg(ContentsCfg):
    interaction: str = "granular_pour"
