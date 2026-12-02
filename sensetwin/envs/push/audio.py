"""Goal-directed pushing with measured withdrawal (tasks section 21)."""

import math
import torch
import warp as wp
from sensetwin.sim.backends import configclass, generic_io_descriptor_warp, warp_capturable
from sensetwin.sim.backends import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, UsdFileCfg
from sensetwin.robots.kinematics import finger_tool_point
from sensetwin.envs.cfg import SensorCfg, SensorsCfg, TaskMetaCfg
from sensetwin.envs.push.cfg import PushCfg, ObservationsCfg
from sensetwin.envs.push.env import PushEnv
from sensetwin.envs.push.mdp import measurements
from sensetwin.content.audio_geometry.push import SIZE, DENSITY, BEVEL, block_geometry
from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import Conditions, finish_when_held, workbench_spec

EVIDENCE_FIELDS = (
    "goal_error_m", "yaw_error_rad", "upright", "height_m", "speed_m_s",
    "angular_speed_rad_s", "robot_peak_load_n", "tool_clearance_m",
    "pushed_distance_m", "table_peak_load_n", "invalid",
)
STATE_DIM = 16 + len(EVIDENCE_FIELDS)


def pushing_conditions(v, cfg):
    finite = True
    for name in EVIDENCE_FIELDS:
        finite = finite & (abs(v.get(name, float("inf"))) < float("inf"))
    return dict(finite=finite, valid=v.get("invalid", True) == 0,
        position=v.get("goal_error_m", float("inf")) <= cfg.goal_tolerance,
        orientation=(abs(v.get("yaw_error_rad", float("inf"))) <= math.radians(cfg.yaw_tolerance_deg))
                    & (v.get("upright", 0) > 0.996),
        supported=(abs(v.get("height_m", float("inf"))-0.02) < 0.002)
                  & (v.get("table_peak_load_n", 0) > 0.1),
        settled=(v.get("speed_m_s", float("inf")) < cfg.success_max_object_speed)
                & (v.get("angular_speed_rad_s", float("inf")) < 0.1),
        pushed=v.get("pushed_distance_m", 0) > 0.15,
        withdrawn=(v.get("tool_clearance_m", 0) > 0.18)
                  & (v.get("robot_peak_load_n", float("inf")) < 0.05))


@warp_capturable(False)
def audio_push_success(env, out):
    pose, velocity, error, yaw, up, height = measurements(env)
    local = pose[:, :3] - env.scene.env_origins
    finite = torch.isfinite(pose).all(dim=1) & torch.isfinite(velocity).all(dim=1)
    outside = (local[:, 0] < 0.2) | (local[:, 0] > 0.8) | (local[:, 1].abs() > 0.43)
    env.invalid |= ~finite | outside | (height > 0.03) | (height < 0)
    robot_load, table_load = env.push_meter.read().reshape(2, 1)
    supported = (height-0.02).abs() < 0.002
    loaded = supported & (robot_load > 0.05) & (table_load > 0.1) & finite
    distance = (local[:, :2]-env.previous_position[:, :2]).norm(dim=1)
    env.pushed_distance += torch.where(loaded & env.previous_loaded, distance, 0.0)
    env.previous_position.copy_(local)
    env.previous_loaded.copy_(loaded)
    tool = env.push_tool.position(env.scene["robot"].data.body_link_pose_w.torch)
    env.push_evidence.copy_(torch.stack((error, yaw, up, height,
        velocity[:, :3].norm(dim=1), velocity[:, 3:].norm(dim=1), robot_load,
        (tool-pose[:, :3]).norm(dim=1), env.pushed_distance, table_load, env.invalid.float()), dim=1))
    good = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for condition in pushing_conditions(dict(zip(EVIDENCE_FIELDS, env.push_evidence.unbind(dim=1))), env.cfg).values():
        good &= condition
    finish_when_held(env, out, good)


@generic_io_descriptor_warp(out_dim=STATE_DIM, observation_type="AudioPushState")
@warp_capturable(False)
def audio_push_state(env, out):
    body = env.scene["block"].data
    pose = body.root_link_pose_w.torch.clone()
    pose[:, :3] -= env.scene.env_origins
    goal = env._reference_pos_torch - env.scene.env_origins
    wp.to_torch(out).copy_(torch.cat((pose, body.root_com_vel_w.torch, goal, env.push_evidence), dim=1))


@configclass
class PushStateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=audio_push_state)
    enable_corruption: bool = False


@configclass
class AudioPushObservationsCfg(ObservationsCfg):
    privileged: PushStateCfg = PushStateCfg()


@configclass
class AudioPushCfg(PushCfg):
    meta: TaskMetaCfg = TaskMetaCfg(task_id="OSL-AudioPush-Warp-v0", version="0.2.0",
        workflow="manager", description="Push a wooden block into its goal, withdraw and settle.",
        tags=("physical", "audio", "push"), requires=("newton.mjwarp", "env.warp.manager"))
    robot: str = "franka_panda"
    scenery: str = "factory"
    observations: AudioPushObservationsCfg = AudioPushObservationsCfg()
    success_max_object_speed: float = 0.01
    sensors: SensorsCfg = SensorsCfg(renderer="ovrtx", entries=(
        SensorCfg(name="scene", kind="camera", role="record", bind="world",
            eye=(0.94, -0.70, 0.49), lookat=(0.48, -0.02, 0.08), up=(0., 0., 1.),
            projection="perspective", fov_deg=46.0, width=1280, height=720,
            clipping_range=(0.005, 1000.0), update_period=0.0),
        SensorCfg(name="contact", kind="contact", bodies="panda_.*finger", history_length=0, update_period=0.0),
        SensorCfg(name="hand_contact", kind="contact", bodies="panda_hand", history_length=0, update_period=0.0),
    ))

    def __post_init__(self):
        super().__post_init__()
        from sensetwin.content.audio_push_assets import build_assets
        block, goal = build_assets()
        self.block_mass = block_geometry()[1][0]
        self.scene.block.spawn = UsdFileCfg(usd_path=block)
        self.scene.goal.spawn = UsdFileCfg(usd_path=goal)
        self.terminations.success = TerminationTermCfg(func=audio_push_success)
        from sensetwin.sim.backends.newton_audio_tap import configure
        self.sim.physics = configure(self.sim.physics)


class AudioPushTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(cfg, state_dim=STATE_DIM, state_terms=("scene_state",),
            success_kind="audio_push_released", objects=("block",), extra={
                "audio_generation": False, "friction": cfg.friction,
                "goal_xy": cfg.goal_xy, "goal_tolerance": cfg.goal_tolerance,
                "minimum_tool_clearance_m": 0.18, "minimum_pushed_travel_m": 0.15,
                "yaw_tolerance_deg": cfg.yaw_tolerance_deg,
                "physical_geometry": dict(size_m=SIZE, density_kg_m3=DENSITY,
                                          bevel_m=BEVEL, mass_kg=cfg.block_mass),
                "contact_channel": "substep solved normal-load peaks per 30 Hz interval; not impulses",
                "state_fields": {"block_rigid_state": [0, 13], "goal_position_m": [13, 16],
                    **{name: [16+i, 17+i] for i, name in enumerate(EVIDENCE_FIELDS)}}})

    def success_check(self, state):
        return Conditions(pushing_conditions(state.task_values, self.cfg))


class AudioPushEnv(PushEnv):
    task_class = AudioPushTask

    def __init__(self, cfg, **kwargs):
        if cfg.scene.num_envs != 1:
            raise ValueError("audio pushing contact integration supports one environment")
        if cfg.sensors.views:
            from sensetwin.content.audio_tap_assets import require_maps
            require_maps()
        from sensetwin.sim.backends.newton_audio_push import PushContactMeter
        self.push_meter = PushContactMeter()
        super().__init__(cfg, **kwargs)

    def _allocate_task_state(self):
        super()._allocate_task_state()
        self.push_tool = finger_tool_point(self.scene["robot"], self.robot_profile.finger_bodies)
        self.push_evidence = torch.zeros((self.num_envs, len(EVIDENCE_FIELDS)), device=self.device)
        self.previous_position = torch.zeros((self.num_envs, 3), device=self.device)
        self.previous_loaded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.pushed_distance = torch.zeros(self.num_envs, device=self.device)
        if self.cfg.sensors.views:
            from sensetwin.envs.scenes.lighting import light_workpiece
            light_workpiece(self)

    def _resample_task(self, env_ids):
        super()._resample_task(env_ids)
        self.previous_position[env_ids] = (self.scene["block"].data.root_link_pose_w.torch[:, :3]
                                          - self.scene.env_origins)[env_ids]
        self.previous_loaded[env_ids] = False
        self.pushed_distance[env_ids] = 0
        self.push_evidence[env_ids] = 0
        self.push_meter.reset()

    def close(self):
        super().close()
        from sensetwin.sim.backends.newton_audio_tap import manager_class
        manager_class().meter = None
