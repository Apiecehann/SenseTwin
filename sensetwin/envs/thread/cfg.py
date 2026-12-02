from sensetwin.paths import REPO_ROOT
"""An isolated original IKEA threaded pair, with no seating weld (docs/02-tasks §15)."""

from pathlib import Path
from sensetwin.sim.backends import RigidObjectCfg, UsdFileCfg, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, configclass, warp_mdp
from sensetwin.envs.ikea.cfg import IkeaTableCfg, leg_cfg
from sensetwin.envs.kit import TaskSceneCfg
from sensetwin.envs.cfg import CameraObsCfg, TaskMetaCfg, EpisodeCfg
from sensetwin.envs.bulb.cfg import RobotObsCfg
from sensetwin.envs.thread.mdp import thread_state, thread_success


@configclass
class ThreadSceneCfg(TaskSceneCfg):
    tabletop: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TableTop",
        spawn=UsdFileCfg(
            usd_path=str(
                REPO_ROOT
                / "assets/wrappers/thread_fixture.usda"
            )
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.45, 0, 0.052)),
    )
    leg_0: RigidObjectCfg = leg_cfg(0, 0.34, 0.09)


@configclass
class StateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=thread_state)
    enable_corruption: bool = False


@configclass
class ObservationsCfg:
    policy: RobotObsCfg = RobotObsCfg()
    privileged: StateCfg = StateCfg()
    camera: CameraObsCfg | None = None


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=warp_mdp().time_out, time_out=True)
    success = TerminationTermCfg(func=thread_success)


@configclass
class ThreadCycleCfg(IkeaTableCfg):
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-ThreadCycle-Warp-v0",
        version="0.1.0",
        workflow="manager",
        description="Advance a real thread, release, regrip and reverse it out.",
        tags=("physical", "thread"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    scene: ThreadSceneCfg = ThreadSceneCfg(
        num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    episode: EpisodeCfg = EpisodeCfg(length_s=240.0, success_hold_s=0.5)
    forward_turn: float = 7.0
    minimum_advance: float = 0.0015
    retained_hold_s: float = 1.0
    lead_tolerance: float = 0.0005
    thread_entry_z: float = 0.023

    def __post_init__(self):
        super().__post_init__()
        # One pair retains large original SDFs in a scene with fewer total shapes.
        self.sim.physics.collision_cfg.sdf_hydroelastic_config.buffer_fraction = 1.0
