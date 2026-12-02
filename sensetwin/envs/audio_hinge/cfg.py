from sensetwin.paths import REPO_ROOT
"""A passive revolute joint operated by the shared Franka."""

from pathlib import Path
from sensetwin.sim.backends import configclass, ArticulationCfg, ImplicitActuatorCfg, UsdFileCfg, ObservationTermCfg, TerminationTermCfg
from sensetwin.envs.drawer.cfg import DrawerCfg, DrawerSceneCfg, ObservationsCfg, StateCfg, TerminationsCfg
from sensetwin.envs.cfg import TaskMetaCfg, EpisodeCfg
from sensetwin.envs.audio_hinge.mdp import hinge_state, hinge_success


@configclass
class HingeStateCfg(StateCfg):
    scene_state = ObservationTermCfg(func=hinge_state)


@configclass
class HingeObsCfg(ObservationsCfg):
    privileged: HingeStateCfg = HingeStateCfg()


@configclass
class HingeDoneCfg(TerminationsCfg):
    success = TerminationTermCfg(func=hinge_success)


@configclass
class HingeSceneCfg(DrawerSceneCfg):
    drawer = None
    hinge: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Hinge",
        spawn=UsdFileCfg(
            usd_path=str(
                REPO_ROOT / "assets/wrappers/audio_hinge.usda"
            )
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.40, 0.06, 0.012), joint_pos={"hinge": 0.0}, joint_vel={"hinge": 0.0}
        ),
        actuators={
            "hinge": ImplicitActuatorCfg(
                joint_names_expr=["hinge"], stiffness=0.0, damping=0.03
            )
        },
    )


@configclass
class HingeCfg(DrawerCfg):
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-AudioHinge-Warp-v0",
        version="0.2.0",
        workflow="manager",
        description="Grasp, open and close a passive hinged panel.",
        tags=("audio", "hinge"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    scene: HingeSceneCfg = HingeSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: HingeObsCfg = HingeObsCfg()
    terminations: HingeDoneCfg = HingeDoneCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=45.0, success_hold_s=0.5)
    open_angle: float = 0.8
    closed_tolerance: float = 0.04
    handle_offset: tuple = (0.16, -0.075, 0.07)
