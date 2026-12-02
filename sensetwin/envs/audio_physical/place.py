"""Cube/plate placement with measured release and withdrawal (tasks section 19)."""

from dataclasses import replace

import torch
import warp as wp

from sensetwin.sim.backends import configclass, generic_io_descriptor_warp, warp_capturable
from sensetwin.sim.backends import ObservationTermCfg, TerminationTermCfg, UsdFileCfg
from sensetwin.robots.kinematics import finger_tool_point, quat_to_matrix
from sensetwin.envs.appearance import AppearanceCfg
from sensetwin.envs.cfg import SensorCfg, SensorsCfg, TaskMetaCfg
from sensetwin.envs.cube_plate.cfg import CubePlateCfg, ObservationsCfg, PrivilegedObsCfg
from sensetwin.envs.cube_plate.env import CubePlateEnv
from sensetwin.envs.cube_plate.task import CubePlateTask
from sensetwin.envs.cube_plate.success import place_on_plate_success
from sensetwin.envs.cube_plate.assets import plate_usable_radius, plate_origin_to_top, CUBE_HALF_HEIGHT
from sensetwin.content.audio_geometry.place import DISC_BEVEL, CUBE_DENSITY, DISC_DENSITY, cube_mesh, disc_mesh
from sensetwin.content.audio_geometry.tap import mass_properties
from sensetwin.envs.mdp.terminations import place_on_plate
from sensetwin.envs.workbench_common import Conditions

EVIDENCE_FIELDS = (
    "lifted", "tool_distance_m", "max_jaw_force_n", "plate_speed_m_s",
    "cube_angular_speed_rad_s", "plate_upright", "pair_load_n",
    "plate_height_error_m", "plate_angular_speed_rad_s",
)


def released_placement(lifted, tool_distance_m, max_jaw_force_n, plate_speed_m_s,
                       cube_angular_speed_rad_s, plate_upright, pair_load_n,
                       plate_height_error_m, plate_angular_speed_rad_s):
    finite = True
    for value in (lifted, tool_distance_m, max_jaw_force_n, plate_speed_m_s,
                  cube_angular_speed_rad_s, plate_upright, pair_load_n,
                  plate_height_error_m, plate_angular_speed_rad_s):
        finite = finite & (abs(value) < float("inf"))
    return (finite & (lifted > 0) & (tool_distance_m > 0.10) & (max_jaw_force_n < 0.1)
            & (plate_speed_m_s < 0.005) & (cube_angular_speed_rad_s < 0.1)
            & (plate_upright > 0.996) & (pair_load_n > 0.05)
            & (plate_height_error_m < 0.0015) & (plate_angular_speed_rad_s < 0.1))


@warp_capturable(False)
def place_success(env, out):
    cube = env.scene["cube"].data
    plate = env.scene["plate"].data
    pose = cube.root_link_pose_w.torch
    receiver = plate.root_link_pose_w.torch
    velocity = cube.root_com_vel_w.torch
    plate_velocity = plate.root_com_vel_w.torch
    env.place_lifted |= pose[:, 2] - env.scene.env_origins[:, 2] > 0.08
    tool = env.place_tool.position(env.scene["robot"].data.body_link_pose_w.torch)
    evidence = torch.stack((env.place_lifted.float(), (tool - pose[:, :3]).norm(dim=1),
        env.jaw_forces().max(dim=1).values, plate_velocity[:, :3].norm(dim=1),
        velocity[:, 3:].norm(dim=1), quat_to_matrix(receiver[:, 3:])[:, 2, 2],
        env.place_pair.read(), (receiver[:, 2] - env.scene.env_origins[:, 2] - 0.004).abs(),
        plate_velocity[:, 3:].norm(dim=1)), dim=1)
    env.place_evidence.copy_(evidence)
    good = released_placement(**dict(zip(EVIDENCE_FIELDS, evidence.unbind(dim=1))))
    good &= torch.isfinite(pose).all(dim=1) & torch.isfinite(receiver).all(dim=1)
    good &= torch.isfinite(evidence).all(dim=1)
    # The inherited predicate owns containment and its one-second hold counter.
    # Clear a failed release gate on both sides so no partial hold leaks through.
    env._hold_torch[~good] = 0
    place_on_plate(env, out, **env.cfg.placement_params)
    env._hold_torch[~good] = 0
    env._first_success_torch[~good] = -1
    wp.to_torch(out).reshape(-1).logical_and_(good)


@generic_io_descriptor_warp(out_dim=9, observation_type="PlacementEvidence")
@warp_capturable(False)
def placement_evidence(env, out):
    wp.to_torch(out).copy_(env.place_evidence)


@configclass
class PlacePrivilegedCfg(PrivilegedObsCfg):
    placement_evidence = ObservationTermCfg(func=placement_evidence)


@configclass
class PlaceObservationsCfg(ObservationsCfg):
    privileged: PlacePrivilegedCfg = PlacePrivilegedCfg()


@configclass
class PlaceCfg(CubePlateCfg):
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-AudioPlace-Warp-v0", version="0.2.0", workflow="manager",
        description="Place a wooden cube on a disc, release and withdraw.",
        tags=("manipulation", "cube_plate", "audio", "place"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    robot: str = "franka_panda"
    scenery: str = "factory"
    appearance: AppearanceCfg = AppearanceCfg()
    observations: PlaceObservationsCfg = PlaceObservationsCfg()
    placement_params: dict = {}
    carry_speed: float = 0.004
    carry_accel: float = 0.0002
    sensors: SensorsCfg = SensorsCfg(renderer="ovrtx", entries=(
        SensorCfg(name="scene", kind="camera", role="record", bind="world",
            eye=(0.94, -0.70, 0.49), lookat=(0.48, -0.02, 0.08), up=(0.0, 0.0, 1.0),
            projection="perspective", fov_deg=46.0, width=1280, height=720,
            clipping_range=(0.005, 1000.0), update_period=0.0),
        SensorCfg(name="contact", kind="contact", bodies="panda_.*finger", history_length=0, update_period=0.0),
        SensorCfg(name="hand_contact", kind="contact", bodies="panda_hand", history_length=0, update_period=0.0),
    ))

    def __post_init__(self):
        super().__post_init__()
        from sensetwin.content.audio_place_assets import build_assets
        cube, plate = build_assets()
        self.scene.cube.spawn = UsdFileCfg(usd_path=cube)
        self.scene.plate.spawn = UsdFileCfg(usd_path=plate)

    def configure_success(self):
        self.placement_params = dict(
            closed_q=self.gripper_closed_q, open_q=self.gripper_open_q,
            inside_radius=plate_usable_radius() - DISC_BEVEL, plate_top=plate_origin_to_top(),
            object_half_height=CUBE_HALF_HEIGHT, height_margin=self.success_height_margin,
            upright_threshold=self.success_upright_threshold,
            gripper_open_ratio=self.success_gripper_open_ratio, max_speed=self.success_max_object_speed,
            hold_steps=self.episode.success_hold_steps(self.sim.dt * self.decimation),
        )
        self.terminations.success = TerminationTermCfg(func=place_success)


class PlaceTask(CubePlateTask):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg
        groups = tuple(replace(g, dim=25, terms=(*g.terms, "placement_evidence"))
                       if g.name == "privileged" else g for g in self.spec.observations.groups)
        metadata = {**self.spec.metadata, "audio_generation": False,
                    "plate_usable_radius": cfg.placement_params["inside_radius"],
                    "physical_geometry": {"cube_density_kg_m3": CUBE_DENSITY,
                        "disc_density_kg_m3": DISC_DENSITY, "disc_bevel_m": DISC_BEVEL,
                        "cube_mass_kg": mass_properties(*cube_mesh(), CUBE_DENSITY)[0],
                        "disc_mass_kg": mass_properties(*disc_mesh(), DISC_DENSITY)[0]},
                    "contact_channel": "cube/disc solved normal load in N at control rate",
                    "state_fields": {name: [16 + i, 17 + i] for i, name in enumerate(EVIDENCE_FIELDS)}}
        self.spec = replace(self.spec, observations=replace(self.spec.observations, groups=groups),
                            success=replace(self.spec.success, goal_region=(cfg.placement_params["inside_radius"],)),
                            metadata=metadata)

    def success_check(self, state):
        base = place_on_plate_success(self.spec.success, state,
            inside_radius=self.cfg.placement_params["inside_radius"],
            plate_top=plate_origin_to_top(), object_half_height=CUBE_HALF_HEIGHT)
        values = state.task_values
        measured = all(name in values for name in EVIDENCE_FIELDS)
        released = bool(released_placement(**{name: values[name] for name in EVIDENCE_FIELDS})) if measured else False
        return Conditions({"on_disc": base.success, "released_and_supported": released})

    def metrics(self):
        return {**super().metrics(), "Task/threshold_inside_radius": self.cfg.placement_params["inside_radius"]}


class PlaceEnv(CubePlateEnv):
    task_class = PlaceTask

    def _allocate_task_state(self):
        super()._allocate_task_state()
        from sensetwin.sim.backends.newton_pair_force import PairNormalForce
        self.place_pair = PairNormalForce(self.sim.physics_manager, ("Cube",), ("Plate",), self.num_envs, self.device)
        self.place_tool = finger_tool_point(self.scene["robot"], self.robot_profile.finger_bodies)
        self.place_lifted = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.place_evidence = torch.zeros((self.num_envs, 9), device=self.device)
        if self.cfg.sensors.views:
            from sensetwin.envs.scenes.lighting import light_workpiece
            light_workpiece(self)

    def _resample_task(self, env_ids):
        super()._resample_task(env_ids)
        self.place_lifted[env_ids] = False
        self.place_evidence[env_ids] = 0
