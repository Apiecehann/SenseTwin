"""Released block collision with named substep evidence (tasks section 20)."""

import torch
import warp as wp

from sensetwin.sim.backends import configclass, generic_io_descriptor_warp, warp_capturable
from sensetwin.sim.backends import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg, UsdFileCfg
from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.envs.audio_motion.cfg import CollideCfg as BaseCollideCfg
from sensetwin.envs.audio_physical.cfg import ObservationsCfg
from sensetwin.envs.audio_physical.env import AudioPhysicalEnv
from sensetwin.content.audio_geometry.collide import BLOCKS, block_geometry
from sensetwin.envs.cfg import EpisodeCfg, SensorCfg, SensorsCfg
from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import Conditions, finish_when_held, workbench_spec

EVIDENCE_FIELDS = (
    "step_impulse_n_s", "step_peak_force_n", "loaded_duration_s", "impact_approach_m_s",
    "total_impulse_n_s", "free_collision", "free_time_at_impact_s",
    "robot_load_at_impact_n", "receiver_speed_before_impact_m_s",
    "receiver_travel_m", "max_speed_m_s", "max_angular_speed_rad_s", "min_upright",
    "max_height_error_m", "tool_clearance_m", "robot_load_n", "invalid",
)
STATE_DIM = 28 + len(EVIDENCE_FIELDS)


def collision_conditions(v):
    finite = True
    for name in EVIDENCE_FIELDS:
        finite = finite & (abs(v.get(name, float("inf"))) < float("inf"))
    return dict(finite=finite, valid=v.get("invalid", True) == 0,
        impact=v.get("free_collision", 0) > 0,
        travel=v.get("receiver_travel_m", 0) > 0.07,
        settled=(v.get("max_speed_m_s", float("inf")) < 0.01)
                & (v.get("max_angular_speed_rad_s", float("inf")) < 0.1),
        supported=(v.get("min_upright", 0) > 0.996)
                  & (v.get("max_height_error_m", float("inf")) < 0.002),
        withdrawn=(v.get("tool_clearance_m", 0) > 0.10)
                  & (v.get("robot_load_n", float("inf")) < 0.05))


@warp_capturable(False)
def collide_success(env, out):
    poses = torch.stack([env.scene[n].data.root_link_pose_w.torch for n in env.object_names], dim=1)
    velocity = torch.stack([env.scene[n].data.root_com_vel_w.torch for n in env.object_names], dim=1)
    local = poses[:, :, :3] - env.scene.env_origins[:, None]
    finite = torch.isfinite(poses).all(dim=(1, 2)) & torch.isfinite(velocity).all(dim=(1, 2))
    off_table = (local[:, :, 0] < 0.2) | (local[:, :, 0] > 0.8) | (local[:, :, 1].abs() > 0.43)
    env.invalid |= ~finite | off_table.any(dim=1) | (local[:, :, 2] < 0).any(dim=1)
    tool = env.release_tool.position(env.scene["robot"].data.body_link_pose_w.torch)
    upright = quat_to_matrix(poses[:, :, 3:].reshape(-1, 4))[:, 2, 2].reshape(env.num_envs, 2)
    values = torch.stack(((local[:, 1, :2]-env.initial_receiver[:, :2]).norm(dim=1),
        velocity[:, :, :3].norm(dim=2).max(dim=1).values,
        velocity[:, :, 3:].norm(dim=2).max(dim=1).values, upright.min(dim=1).values,
        (local[:, :, 2]-0.02).abs().max(dim=1).values,
        (tool[:, None]-poses[:, :, :3]).norm(dim=2).min(dim=1).values,
        env.robot_contact.read(), env.invalid.float()), dim=1)
    env.collision_evidence.copy_(torch.cat((env.collision_meter.read()[None], values), dim=1))
    good = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for condition in collision_conditions(dict(zip(EVIDENCE_FIELDS, env.collision_evidence.unbind(dim=1)))).values():
        good &= condition
    finish_when_held(env, out, good)


@generic_io_descriptor_warp(out_dim=STATE_DIM, observation_type="AudioCollisionState")
@warp_capturable(False)
def collision_state(env, out):
    values = []
    for name in env.object_names:
        data = env.scene[name].data
        pose = data.root_link_pose_w.torch.clone()
        pose[:, :3] -= env.scene.env_origins
        values.extend((pose, data.root_com_vel_w.torch))
    wp.to_torch(out).copy_(torch.cat((*values, env.jaw_forces(), env.collision_evidence), dim=1))


@configclass
class CollisionStateCfg(ObservationGroupCfg):
    scene_state = ObservationTermCfg(func=collision_state)
    enable_corruption: bool = False


@configclass
class CollisionObservationsCfg(ObservationsCfg):
    privileged: CollisionStateCfg = CollisionStateCfg()


@configclass
class CollideCfg(BaseCollideCfg):
    robot: str = "franka_panda"
    scenery: str = "factory"
    episode: EpisodeCfg = EpisodeCfg(length_s=30.0, success_hold_s=0.5)
    success_max_object_speed: float = 0.01
    observations: CollisionObservationsCfg = CollisionObservationsCfg()
    sensors: SensorsCfg = SensorsCfg(renderer="ovrtx", entries=(
        SensorCfg(name="scene", kind="camera", role="record", bind="world",
            eye=(0.94, -0.70, 0.49), lookat=(0.48, -0.02, 0.08), up=(0., 0., 1.),
            projection="perspective", fov_deg=46.0, width=1280, height=720,
            clipping_range=(0.005, 1000.0), update_period=0.0),
        SensorCfg(name="contact", kind="contact", bodies="panda_.*finger", history_length=0, update_period=0.0),
        SensorCfg(name="hand_contact", kind="contact", bodies="panda_hand", history_length=0, update_period=0.0),
        SensorCfg(name="left", kind="audio", role="observe", renderer="pbr",
                  microphone_model="empirical_reference",
            bind="world", pos=(0.22, -0.38, 0.28), rot=(0., 0., 0., 1.)),
        SensorCfg(name="right", kind="audio", role="observe", renderer="pbr",
                  microphone_model="empirical_reference",
            bind="world", pos=(0.78, 0.38, 0.28), rot=(0., 0., 0., 1.)),
    ))

    def __post_init__(self):
        super().__post_init__()
        from sensetwin.content.audio_collide_assets import build_assets
        from sensetwin.sim.backends.newton_audio_tap import configure
        for name, path in build_assets().items():
            getattr(self.scene, name).spawn = UsdFileCfg(usd_path=path)
        self.meta.version = "0.2.0"
        self.meta.description = "Robot launches a metal block into a free wooden block, then both settle."
        self.terminations.success = TerminationTermCfg(func=collide_success)
        self.sim.physics.solver_cfg.iterations = 50
        self.sim.physics = configure(self.sim.physics)
        for path in ("*/AudioSpecimen/*", "*/AudioSupport/*"):
            self.contact_materials[path] = dict(
                priority=3, mu=0.15, condim=3, point_contact=True,
                mu_torsional=0.0, mu_rolling=0.0,
                ke=250000.0, kd=320.0, kf=1000.0,
            )


class CollideTask(Task):
    def __init__(self, cfg):
        self.spec = workbench_spec(cfg, state_dim=STATE_DIM, state_terms=("scene_state",),
            success_kind="audio_free_collision", objects=("specimen", "support"), extra={
                "audio_generation": False, "contact_channel": "solver-substep pair and robot evidence",
                "physical_geometry": {name: dict(size_m=v["size"], density_kg_m3=v["density"],
                    mass_kg=block_geometry(name)[1][0], bevel_m=0.001) for name, v in BLOCKS.items()},
                "contact_friction": 0.15,
                "state_fields": {"specimen_rigid_state": [0, 13], "support_rigid_state": [13, 26],
                    "jaw_load_n": [26, 28], **{name: [28+i, 29+i] for i, name in enumerate(EVIDENCE_FIELDS)}}})

    def success_check(self, state):
        return Conditions(collision_conditions(state.task_values))


class CollideEnv(AudioPhysicalEnv):
    task_class = CollideTask

    def __init__(self, cfg, **kwargs):
        if cfg.scene.num_envs != 1:
            raise ValueError("released collision currently requires num_envs=1")
        from sensetwin.sim.backends.newton_audio_collide import CollisionContactMeter
        if cfg.sensors.views:
            from sensetwin.content.audio_tap_assets import require_maps
            require_maps()
        self.collision_meter = CollisionContactMeter()
        super().__init__(cfg, **kwargs)

    def _allocate_task_state(self):
        super()._allocate_task_state()
        from sensetwin.sim.backends.newton_pair_force import PairNormalForce
        self.robot_contact = PairNormalForce(self.sim.physics_manager,
            ("AudioSpecimen", "AudioSupport"), ("/Robot/",), self.num_envs, self.device)
        self.collision_evidence = torch.zeros((self.num_envs, len(EVIDENCE_FIELDS)), device=self.device)
        self.initial_receiver = torch.zeros((self.num_envs, 3), device=self.device)
        if self.cfg.sensors.views:
            from sensetwin.envs.scenes.lighting import light_workpiece
            light_workpiece(self)

    def _resample_task(self, env_ids):
        super()._resample_task(env_ids)
        self.initial_receiver[env_ids] = (self.scene["support"].data.root_link_pose_w.torch[:, :3]
                                        - self.scene.env_origins)[env_ids]
        self.collision_meter.reset()
        self.collision_evidence.zero_()

    def close(self):
        super().close()
        from sensetwin.sim.backends.newton_audio_tap import manager_class
        manager_class().meter = None
