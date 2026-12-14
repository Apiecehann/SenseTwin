"""Scene-owned acoustic graph and live-label binding for Sonic Collide."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from sensetwin.content.audio_geometry.collide import BLOCKS, block_geometry
from sensetwin.envs.audio_motion.acceptance_microphones import (
    microphone_entries, microphone_specs, microphones,
    resolved_microphone_pose,
)
from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.sensors.audio.pbr_engine.core.microphone import MicrophoneFrame
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.scene_solid import (
    solid_block_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.scene_table import (
    table_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import PortSpec
from sensetwin.sensors.audio.pbr_engine.physics.group.model import (
    GroupObject, ObjectPose,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.frames import (
    GroupObjectFrame,
)

MEMBERS = ("table", "specimen", "support", "left_finger",
           "right_finger", "hand")
ENTITIES = {
    "table": "Table", "specimen": "AudioSpecimen", "support": "AudioSupport",
    "left_finger": "panda_leftfinger", "right_finger": "panda_rightfinger",
    "hand": "panda_hand",
}
SCENE_ENTITIES = {"table": "table", "specimen": "specimen",
                  "support": "support"}
MATERIALS = {member: "steel" for member in MEMBERS}
MATERIALS.update(table="hardwood", support="hardwood")
_TABLE_SPACING_M = 0.05
# USD collider dimensions/masses at recorder-body origin proxies.
_ROBOT_DIMS = {"left_finger": (0.0175, 0.0152, 0.0165),
               "right_finger": (0.0175, 0.0152, 0.0165),
               "hand": (0.08, 0.08, 0.12)}
_ROBOT_MASSES = {"left_finger": 0.015, "right_finger": 0.015, "hand": 0.73}
def _axis(limit, spacing):
    count = math.ceil(limit / spacing)
    return tuple(i * spacing for i in range(-count, count + 1)
                 if abs(i * spacing) <= limit + 1e-12)

def _face_center_ports(prefix, dims):
    ports = []
    for axis in range(3):
        for sign, suffix in ((-1.0, "minus"), (1.0, "plus")):
            position = [0.0, 0.0, 0.0]
            normal = [0.0, 0.0, 0.0]
            direction = [0.0, 0.0, 0.0]
            position[axis] = sign * dims[axis] / 2.0
            normal[axis] = sign
            direction[(axis + 1) % 3] = 1.0
            ports.append(PortSpec(
                f"{prefix}_{suffix}{axis}", "point",
                position=tuple(position), normal=tuple(normal),
                direction=tuple(direction), radius_m=0.001))
    return tuple(ports)

def _traction_element(element, ports, mass):
    return replace(element, ports=ports, rigid_body=True,
                   vector_traction=True, rigid_mass_kg=mass)

def _block_spec(name, dims, mass=None):
    mass = block_geometry(name)[1][0] if mass is None else mass
    base = solid_block_scene(MATERIALS[name], dims, local_mass_kg=mass)
    ports = _face_center_ports("face", dims)
    element = _traction_element(base.elements[0], ports, mass)
    refs = tuple(f"block.{port.id}" for port in ports)
    return replace(base, elements=(element,), junctions=(),
                   contact_ports=refs, support_ports=refs)

def _table_spec(dims):
    base = table_scene(MATERIALS["table"], dims)
    mass = float(np.prod(dims)) * 720.0
    ports = []
    inset = _TABLE_SPACING_M / 2.0
    xs = _axis(dims[0] / 2.0 - inset, _TABLE_SPACING_M)
    ys = _axis(dims[1] / 2.0 - inset, _TABLE_SPACING_M)
    grid = tuple((x, y) for x in xs for y in ys)
    for index, (x, y) in enumerate(grid):
        ports.append(PortSpec(
            f"sliding_{index}", "point",
            position=(x, y, dims[2] / 2.0),
            normal=(0.0, 0.0, 1.0)))
    element = _traction_element(base.elements[0], ports, mass)
    refs = tuple(f"plate.{port.id}" for port in ports)
    return replace(base, elements=(element,), junctions=(),
                   contact_ports=refs, support_ports=refs)

def group_specs(cfg):
    """Build table and block graphs from the scene's physical geometry."""
    table_dims = tuple(float(value) for value in cfg.scene.table.spawn.size)
    dims = {"table": table_dims}
    dims.update({name: tuple(float(value) for value in BLOCKS[name]["size"])
                 for name in ("specimen", "support")})
    specs = {
        "table": _table_spec(dims["table"]),
        "specimen": _block_spec("specimen", dims["specimen"]),
        "support": _block_spec("support", dims["support"]),
    }
    specs.update({name: _block_spec(name, _ROBOT_DIMS[name],
                                   _ROBOT_MASSES[name])
                  for name in _ROBOT_DIMS})
    return specs

def _path_has_entity(label, entity):
    return entity in str(label).replace("\\", "/").split("/")

def _shape_labels(labels, entity, member):
    found = tuple(label for label in labels if _path_has_entity(label, entity))
    if entity == "panda_hand":
        fingers = ("panda_leftfinger", "panda_rightfinger")
        found = tuple(label for label in found
                      if not any(finger in label for finger in fingers))
    if not found:
        raise ValueError(
            f"audio label probe found no shape for {member} ({entity}); "
            f"available shapes: {list(labels)}")
    return found

def _body_label(labels, entity, member):
    found = tuple(label for label in labels if _path_has_entity(label, entity))
    if len(found) != 1:
        raise ValueError(
            f"audio label probe needs one body for {member} ({entity}), "
            f"found {list(found)}; available bodies: {list(labels)}")
    return found[0]

def _robot_mappings(member, entity, shapes, bodies, shape_body):
    selected = _shape_labels(shapes, entity, member)
    ids = {int(shape_body[shapes.index(label)]) for label in selected}
    labels = {bodies[index] for index in ids}
    if len(labels) != 1:
        raise ValueError(
            f"audio label probe needs one recorder body for {member}, "
            f"found {sorted(labels)} from shapes {list(selected)}")
    return {label: member for label in selected}, labels.pop()

def _scene_mappings(member, entity, shapes, bodies):
    selected = _shape_labels(shapes, entity, member)
    return ({label: member for label in selected},
            _body_label(bodies, entity, member))

def _probe_mappings(shapes, bodies, shape_body):
    shape_members, body_members = {}, {}
    for member, entity in ENTITIES.items():
        if member in _ROBOT_DIMS:
            mapped, body = _robot_mappings(
                member, entity, shapes, bodies, shape_body)
        else:
            mapped, body = _scene_mappings(member, entity, shapes, bodies)
        shape_members.update(mapped)
        body_members[body] = member
    return shape_members, body_members

def _contact_policy(cfg):
    names = (
        "establish_force_n", "release_force_n", "establish_speed_m_s",
        "min_duration_s", "release_duration_s", "capture_radius_m",
        "preload_window_s", "impact_closing_speed_m_s",
        "impact_normal_impulse_ns", "macro_separation_s",
        "friction_slip_epsilon_m_s", "world_frame", "summary_capacity")
    return {name: getattr(cfg, name) for name in names}

def _replace_contact_cfg(env, bound):
    env.cfg.sensors.automatic_contacts = bound
    runtime = getattr(env, "_automatic_contact_runtime", None)
    if runtime is not None:
        runtime.cfg = bound

def bind_automatic_contact_labels(env):
    """Replace provisional maps with exact labels read from the built model."""
    recorder = getattr(env, "_automatic_contact_recorder", None)
    shapes = getattr(recorder, "shape_labels", ())
    bodies = getattr(recorder, "body_labels", ())
    shape_body = getattr(recorder, "_shape_body_cpu",
                         getattr(recorder, "shape_body", ()))
    if not shapes or not bodies or not shape_body:
        raise RuntimeError(
            "automatic audio capture needs a ready Newton contact recorder "
            "with shape and body labels")
    shape_members, body_members = _probe_mappings(shapes, bodies, shape_body)
    values = dict(
        shape_members=shape_members, body_members=body_members,
        external_shapes=(), ignored_shapes=(), external_radii_m={},
        body_to_member=_body_transforms(),
    )
    bound = AutomaticContactCfg(
        **values, **_contact_policy(env.cfg.sensors.automatic_contacts))
    _replace_contact_cfg(env, bound)
    return bound

def _body_transforms():
    return {member: {
        "position_m": (0.0, 0.0, 0.0),
        "quaternion_world_xyzw": (0.0, 0.0, 0.0, 1.0),
    } for member in MEMBERS}

def _tensor_values(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)
def _rotation(quaternion_wxyz):
    norm = float(np.linalg.norm(quaternion_wxyz))
    x, y, z, w = np.asarray(quaternion_wxyz, dtype=float) / norm
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
         2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
         2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w),
         1 - 2 * (x * x + y * y)),
    )
def _robot_pose(env, body_name):
    data = env.scene["robot"].data
    index = list(data.body_names).index(body_name)
    return _tensor_values(data.body_link_pose_w.torch[0, index])

class AcceptanceAudioObserver:
    """Read collision and recorder-proxy bodies into one causal observation."""

    def __init__(self, env):
        if int(env.cfg.scene.num_envs) != 1:
            raise ValueError("acceptance audio artifacts require num_envs=1")
        self.env = env
        self.specs = group_specs(env.cfg)
        self._mic_entries = microphone_entries(env.cfg)
        self.mics = (microphone_specs(self._mic_entries)
                     if self._mic_entries else microphones())
        self.contacts = bind_automatic_contact_labels(env)
        self.body_entities = {
            member: label.rsplit("/", 1)[-1]
            for label, member in self.contacts.body_members.items()}
        self.masses = {
            "table": float(np.prod(tuple(
                env.cfg.scene.table.spawn.size))) * 720.0,
            "specimen": block_geometry("specimen")[1][0],
            "support": block_geometry("support")[1][0],
            **_ROBOT_MASSES,
        }

    def objects(self):
        objects = []
        for member in MEMBERS:
            if member in _ROBOT_DIMS:
                pose = _robot_pose(self.env, self.body_entities[member])
            else:
                entity = SCENE_ENTITIES[member]
                pose = _tensor_values(
                    self.env.scene[entity].data.root_link_pose_w.torch[0])
            objects.append(GroupObject(
                member, self.specs[member], float(self.masses[member]),
                pose=ObjectPose(tuple(pose[:3]), _rotation(pose[3:])),
                is_static=member == "table"))
        return tuple(objects)

    def microphone_frame(self, time_s):
        if not self._mic_entries:
            poses = tuple(spec.pose for spec in self.mics)
        else:
            poses = tuple(resolved_microphone_pose(self.env, entry)
                          for entry in self._mic_entries)
        return MicrophoneFrame(float(time_s), poses)

    def observation(self, duration_s, seed, objects, frames, mic_frames):
        table_dims = tuple(self.env.cfg.scene.table.spawn.size)
        n_samples = round(float(duration_s) * 48000)
        if n_samples <= 0:
            raise ValueError("audio observation needs a positive duration")
        return CausalSceneObservation(
            mechanism_kind="group_impact", duration_s=float(duration_s),
            n_samples=n_samples, seed=int(seed),
            primary_material="hardwood", secondary_material="steel",
            slide_surface_material="hardwood", table_material="hardwood",
            contact_mu=0.15, table_dims_m=table_dims,
            specimen_dims_m=tuple(BLOCKS["specimen"]["size"]),
            support_dims_m=tuple(BLOCKS["support"]["size"]),
            primary_geometry_basis="kit table collider",
            secondary_geometry_basis="content.audio_geometry.collide.BLOCKS",
            group_objects=objects, group_object_frames=frames,
            group_auto_measured=False, events=[], friction_sources=(),
            microphones=self.mics, microphone_frames=mic_frames,
            provenance_note=(
                "Sonic Collide base; robot contacts use recorder-body rigid "
                "proxies; automatic contacts applied offline"),
        )
