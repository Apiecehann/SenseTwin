"""Scene-owned acoustic graph and live-label binding for rigid contact."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from sensetwin.envs.audio_motion.acceptance_microphones import (
    microphone_entries, microphone_specs, microphones,
    resolved_microphone_pose,
)
from .rigid_cuboids import blocks, contact_mu
from sensetwin.envs.audio_motion.collider_geometry import (
    robot_collider_geometry, robot_pose, rotation, tensor_values,
)
from sensetwin.sensors.audio.pbr_engine.core.microphone import MicrophoneFrame
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from .rigid_graphs import group_specs
from sensetwin.sensors.audio.pbr_engine.physics.group.model import (
    GroupObject, ObjectPose,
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
_ROBOT_MEMBERS = ("left_finger", "right_finger", "hand")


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

def _probe_mappings(shapes, bodies, shape_body, entities):
    shape_members, body_members = {}, {}
    for member, entity in entities.items():
        if member in _ROBOT_MEMBERS:
            mapped, body = _robot_mappings(
                member, entity, shapes, bodies, shape_body)
        else:
            mapped, body = _scene_mappings(member, entity, shapes, bodies)
        shape_members.update(mapped)
        body_members[body] = member
    return shape_members, body_members

def _replace_contact_cfg(env, bound):
    env.cfg.sensors.automatic_contacts = bound
    runtime = getattr(env, "_automatic_contact_runtime", None)
    if runtime is not None:
        runtime.cfg = bound
def bind_automatic_contact_labels(env, robot_geometry=None):
    """Replace provisional maps with exact labels read from the built model."""
    recorder = getattr(env, "_automatic_contact_recorder", None)
    shapes = getattr(recorder, "shape_labels", ())
    bodies = getattr(recorder, "body_labels", ())
    shape_body = getattr(recorder, "_shape_body_cpu",
                         getattr(recorder, "shape_body", ()))
    if not all((shapes, bodies, shape_body)):
        raise RuntimeError(
            "automatic audio capture needs a ready Newton contact recorder "
            "with shape and body labels")
    entities = ENTITIES.copy()
    pair = blocks(env.cfg)
    if pair:
        entities.update({k: v.label for k, v in pair.items()})
        entities["table"] = env.cfg.scene.table.prim_path.rsplit("/", 1)[-1]
    shape_members, body_members = _probe_mappings(
        shapes, bodies, shape_body, entities)
    values = dict(
        shape_members=shape_members, body_members=body_members,
        external_shapes=(), ignored_shapes=(), external_radii_m={},
        body_to_member=_body_transforms(robot_geometry),
    )
    bound = replace(env.cfg.sensors.automatic_contacts, **values)
    _replace_contact_cfg(env, bound)
    return bound

def _body_transforms(robot_geometry):
    geometry = robot_geometry or {}
    return {member: {
        "position_m": geometry[member].offset_m if member in geometry else (
            0.0, 0.0, 0.0),
        "quaternion_world_xyzw": (0.0, 0.0, 0.0, 1.0),
    } for member in MEMBERS}

class AcceptanceAudioObserver:
    """Read collision and recorder-proxy bodies into one causal observation."""

    def __init__(self, env):
        if int(env.cfg.scene.num_envs) != 1:
            raise ValueError("acceptance audio artifacts require num_envs=1")
        self.env = env
        robot_bodies = {member: ENTITIES[member]
                        for member in _ROBOT_MEMBERS}
        self.robot_geometry = robot_collider_geometry(env, robot_bodies)
        self.specs = group_specs(env.cfg, self.robot_geometry)
        self._mic_entries = microphone_entries(env.cfg)
        self.mics = (microphone_specs(self._mic_entries)
                     if self._mic_entries else microphones())
        self.contacts = bind_automatic_contact_labels(env, self.robot_geometry)
        self.body_entities = {
            member: label.rsplit("/", 1)[-1]
            for label, member in self.contacts.body_members.items()}
        self.masses = {k: v.elements[0].rigid_mass_kg
                       for k, v in self.specs.items()}
        self._configure_pair(env.cfg)

    def _configure_pair(self, cfg):
        self.entities = SCENE_ENTITIES.copy()
        self.fixed = {"table"}
        self.mu = 0.15
        self.source = "Sonic Collide diagnostic presets"
        pair = blocks(cfg)
        self.declared = bool(pair)
        if pair:
            self.entities.update({k: v.entity for k, v in pair.items()})
            self.fixed.update(k for k, v in pair.items() if v.fixed)
            self.mu = contact_mu(cfg, *(v.label for v in pair.values()))
            self.source = "declared SI cuboids"

    def objects(self):
        objects = []
        for member in MEMBERS:
            if member in _ROBOT_MEMBERS:
                pose = robot_pose(self.env, self.body_entities[member])
                offset = self.robot_geometry[member].offset_m
                pose[:3] += np.asarray(rotation(pose[3:])) @ offset
            else:
                entity = self.entities[member]
                pose = tensor_values(
                    self.env.scene[entity].data.root_link_pose_w.torch[0])
            objects.append(GroupObject(
                member, self.specs[member], float(self.masses[member]),
                pose=ObjectPose(tuple(pose[:3]), rotation(pose[3:])),
                is_static=member in self.fixed,
                actuated=member in _ROBOT_MEMBERS))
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
        first = self.specs["specimen"].elements[0]
        second = self.specs["support"].elements[0]
        runtime = getattr(self.env, "_automatic_contact_runtime", None)
        live = getattr(runtime, "live_audio", None)
        return CausalSceneObservation(
            microphone_seed=int(getattr(live, "seed", seed)),
            mechanism_kind="group_impact", duration_s=float(duration_s),
            n_samples=n_samples, seed=int(seed),
            primary_material=second.material,
            secondary_material=first.material,
            slide_surface_material=second.material, table_material="hardwood",
            contact_mu=self.mu, table_dims_m=table_dims,
            specimen_dims_m=first.dims_m,
            support_dims_m=second.dims_m,
            primary_geometry_basis="kit table collider",
            secondary_geometry_basis=self._geometry_basis(),
            group_objects=objects, group_object_frames=frames,
            group_auto_measured=False, events=[], friction_sources=(),
            microphones=self.mics, microphone_frames=mic_frames,
            provenance_note=(
                self.source + "; automatic contact evidence; "
                + self._geometry_note()),
        )

    def _geometry_basis(self):
        if self.declared:
            return self.source + "; " + self._geometry_note()
        if all(value.exact for value in self.robot_geometry.values()):
            return "usd_collider_descriptors"
        return "usd_collider_descriptors:approximated"

    def _geometry_note(self):
        if all(value.exact for value in self.robot_geometry.values()):
            return "robot geometry extracted from actual USD colliders"
        return ("robot multi-collider bounds approximated; excluded from "
                "physical-realness acceptance")
