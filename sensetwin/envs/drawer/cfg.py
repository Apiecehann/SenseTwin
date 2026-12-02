from sensetwin.paths import REPO_ROOT
"""Fixed cabinet, passive slider and graspable handle (docs/02-tasks §15)."""

from pathlib import Path
from sensetwin.sim.backends import ArticulationCfg, ImplicitActuatorCfg, UsdFileCfg, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, configclass, warp_mdp
from sensetwin.envs.button.cfg import ButtonCfg, ButtonSceneCfg
from sensetwin.envs.bulb.cfg import RobotObsCfg
from sensetwin.envs.cfg import CameraObsCfg, EpisodeCfg, TaskMetaCfg
from sensetwin.envs.drawer.mdp import drawer_state, drawer_success


@configclass
class DrawerSceneCfg(ButtonSceneCfg):
    button = None
    drawer: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Drawer",
        spawn=UsdFileCfg(
            usd_path=str(
                REPO_ROOT / "assets/wrappers/drawer.usda"
            )
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.50, 0, 0.026), joint_pos={"slide": 0}, joint_vel={"slide": 0}
        ),
        actuators={
            "slide": ImplicitActuatorCfg(
                joint_names_expr=["slide"], stiffness=0, damping=4
            )
        },
    )


@configclass
class StateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=drawer_state)
    enable_corruption: bool = False


@configclass
class ObservationsCfg:
    policy: RobotObsCfg = RobotObsCfg()
    privileged: StateCfg = StateCfg()
    camera: CameraObsCfg | None = None


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=drawer_success)


@configclass
class DrawerCfg(ButtonCfg):
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-DrawerCycle-Warp-v0",
        version="0.1.0",
        workflow="manager",
        description="Grasp the handle, open a passive drawer, close it and release.",
        tags=("physical", "drawer"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    scene: DrawerSceneCfg = DrawerSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=30, success_hold_s=0.75)
    gripper_closed_q: float = 0.006
    open_distance: float = 0.10
    closed_tolerance: float = 0.003
    success_max_object_speed: float = 0.01
    hydroelastic_grasp: bool = True
    hydroelastic_max_resolution: int = 64
    contact_condim: int = 6
