"""Supported tapping with substep evidence and a recorded 34-value state."""

import torch
import warp as wp
from sensetwin.sim.backends import configclass, generic_io_descriptor_warp, warp_capturable, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, RigidObjectCfg, UsdFileCfg, RigidBodyPropertiesCfg
from sensetwin.envs.audio_physical.cfg import TapCfg as BaseTapCfg, ObservationsCfg
from sensetwin.envs.audio_physical.env import AudioPhysicalEnv
from sensetwin.envs.audio_physical.mdp import geometry, audio_state
from sensetwin.envs.audio_physical.task import AudioPhysicalTask
from sensetwin.envs.cfg import SensorCfg, SensorsCfg
from sensetwin.content.audio_geometry.tap import striker_mesh, board_mesh, mass_properties, STRIKER_DENSITY, BOARD_DENSITY, STRIKER_POSITION, BOARD_POSITION
from sensetwin.envs.workbench_common import finish_when_held, workbench_spec, Conditions


def supported_completion(impacts, gap, speed, displacement, upright):
    return (impacts >= 3) & (gap > 0.035) & (speed < 0.01) & (displacement < 0.02) & (upright > 0.996)


@warp_capturable(False)
def tap_success(env, out):
    pose, velocity, support, relative, gap, _ = geometry(env)
    values = env.tap_meter.read()
    env.impacts[:] = values[5].to(torch.int32)
    env.normal_force[:] = values[1]
    env.contact[:] = values[2] > 0
    local = pose[:, :3] - env.scene.env_origins
    board = env.scene["support"].data
    board_velocity = board.root_com_vel_w.torch
    board_local = support[:, :3] - env.scene.env_origins
    board_speed = board_velocity[:, :3].norm(dim=1)
    env.tap_metrics[:, :5] = values[:5]
    env.tap_metrics[:, 5] = board_speed
    env.lifted |= local[:, 2] > 0.10
    finite = torch.isfinite(pose).all(dim=1) & torch.isfinite(velocity).all(dim=1)
    finite &= torch.isfinite(support).all(dim=1) & torch.isfinite(board_velocity).all(dim=1)
    env.invalid |= ~finite | (local[:, 2] < -0.005) | (board_local[:, 2] < 0.015)
    from sensetwin.robots.kinematics import quat_to_matrix
    displacement = (board_local - torch.tensor(BOARD_POSITION, device=env.device)).norm(dim=1)
    upright = quat_to_matrix(support[:, 3:])[:, 2, 2]
    good = supported_completion(env.impacts, gap, board_speed, displacement, upright)
    finish_when_held(env, out, good & env.lifted & ~env.invalid)


@generic_io_descriptor_warp(out_dim=34, observation_type="AudioTapState")
@warp_capturable(False)
def tap_state(env, out):
    audio_state(env, env.tap_base_state)
    values = wp.to_torch(out)
    values[:, :28] = wp.to_torch(env.tap_base_state)
    values[:, 28:] = env.tap_metrics


@configclass
class TapStateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=tap_state)
    enable_corruption: bool = False


@configclass
class TapObservationsCfg(ObservationsCfg):
    privileged: TapStateCfg = TapStateCfg()


@configclass
class TapCfg(BaseTapCfg):
    robot: str = "franka_panda"
    scenery: str = "factory"
    sensors: SensorsCfg = SensorsCfg(
        renderer="ovrtx",
        entries=(
            SensorCfg(
                name="scene", kind="camera", role="record", bind="world",
                eye=(0.97, -0.62, 0.48), lookat=(0.49, -0.015, 0.10),
                up=(0.0, 0.0, 1.0), projection="perspective", fov_deg=42.0,
                width=1280, height=720, clipping_range=(0.005, 1000.0),
                update_period=0.0,
            ),
            SensorCfg(name="contact", kind="contact", bodies="panda_.*finger",
                      history_length=0, update_period=0.0),
            SensorCfg(name="hand_contact", kind="contact", bodies="panda_hand",
                      history_length=0, update_period=0.0),
        ),
    )
    observations: TapObservationsCfg = TapObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        from sensetwin.content.audio_tap_assets import build_assets
        from sensetwin.sim.backends.newton_audio_tap import configure
        striker, board = striker_mesh(), board_mesh()
        paths = build_assets((striker, mass_properties(*striker, STRIKER_DENSITY)),
                             (board, mass_properties(*board, BOARD_DENSITY)))
        self.scene.specimen = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/AudioSpecimen",
            spawn=UsdFileCfg(usd_path=paths[0]), init_state=RigidObjectCfg.InitialStateCfg(pos=STRIKER_POSITION))
        self.scene.support = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/AudioSupport",
            spawn=UsdFileCfg(usd_path=paths[1]), init_state=RigidObjectCfg.InitialStateCfg(pos=BOARD_POSITION))
        self.scene.tap_fixture = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/TapFixture",
            spawn=UsdFileCfg(usd_path=paths[2], rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.1, 0.0)))
        self.meta.version = "0.2.0"
        self.support_half_height = 0.009
        self.gripper_closed_q = 0.023
        self.terminations.success = TerminationTermCfg(func=tap_success)
        self.sim.physics.solver_cfg.iterations = 50
        self.sim.physics = configure(self.sim.physics)
        self.contact_materials["*/AudioSupport/*"].update(priority=3, ke=250000.0, kd=320.0, mu=0.5)
        self.contact_materials["*/TapFixture/*"] = dict(priority=3, ke=250000.0, kd=320.0, mu=0.5, condim=3, point_contact=True)


class TapTask(AudioPhysicalTask):
    def __init__(self, cfg):
        super().__init__(cfg)
        extra = dict(self.spec.metadata)
        extra.update(contact_channel="solver-substep aggregates; no acoustic waveform",
                     state_fields={**extra["state_fields"], "step_impulse_n_s": [28,29],
                        "step_peak_force_n": [29,30], "loaded_duration_s": [30,31],
                        "impact_approach_m_s": [31,32], "total_impulse_n_s": [32,33],
                        "board_speed_m_s": [33,34]})
        self.spec = workbench_spec(cfg, state_dim=34, state_terms=("scene_state",),
                                  success_kind="audio_tap", objects=("specimen", "support"), extra=extra)

    def success_check(self, state):
        v = state.task_values
        return Conditions(dict(lifted=bool(v.get("lifted", False)), valid=v.get("invalid", True) is False,
            supported=bool(supported_completion(v.get("impacts",0), v.get("gap",0),
                v.get("board_speed_m_s",float("inf")), v.get("board_displacement_m",float("inf")),
                v.get("board_upright",0)))))


class TapEnv(AudioPhysicalEnv):
    task_class = TapTask

    def __init__(self, cfg, **kwargs):
        if cfg.scene.num_envs != 1:
            raise ValueError("supported tap currently requires num_envs=1")
        from sensetwin.sim.backends.newton_audio_tap import TapContactMeter
        if cfg.sensors.views:
            from sensetwin.content.audio_tap_assets import require_maps
            require_maps()
        self.tap_meter = TapContactMeter()
        super().__init__(cfg, **kwargs)

    def _allocate_task_state(self):
        super()._allocate_task_state()
        if self.cfg.sensors.views:
            from sensetwin.envs.scenes.lighting import light_workpiece
            light_workpiece(self)
        self.tap_metrics = torch.zeros((1,6), device=self.device)
        self.tap_base_state = wp.zeros((1,28), device=self.device)

    def _resample_task(self, env_ids):
        super()._resample_task(env_ids)
        self.tap_meter.reset()
        self.tap_metrics.zero_()

    def close(self):
        super().close()
        from sensetwin.sim.backends.newton_audio_tap import manager_class
        manager_class().meter = None
