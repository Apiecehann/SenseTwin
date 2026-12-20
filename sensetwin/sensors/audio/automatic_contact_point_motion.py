"""Place independent point sources and receivers on the solver clock."""

from dataclasses import dataclass, replace
from itertools import pairwise
from types import MappingProxyType

from .automatic_contact_geometry import quaternion_from_matrix
from .automatic_contact_model_validation import quaternion
from .automatic_contact_pose_track import step_poses
from .pbr_engine.core.point_binding import absolute_sample
from .pbr_engine.render.listener import _frames, _specs
from .pbr_engine.render.point_motion import Motion


@dataclass(frozen=True)
class _Step:
    objects: tuple
    scenes: MappingProxyType


def independent_members(obs):
    constraints = (*obs.group_holds, *obs.group_supports, *obs.group_loads,
                   *obs.group_preloads, *obs.group_support_preloads)
    if constraints:
        raise ValueError("tracked points require independent members")


def trajectory(scene, placements, listen):
    def track(binding):
        try:
            frames = placements(binding)
            pairs = zip(binding.clock, pairwise(frames), strict=True)
            world = binding.context.world
            return tuple(_step(scene, world, listen, step, a, b)
                         for step, (a, b) in pairs)
        except ValueError as error:
            message = f"capture {binding.sample_index} {error}"
            raise ValueError(message) from error

    return track


def poses(binding, registry):
    for step in binding.clock:
        yield step_poses(binding, step)
    yield tuple(_endpoint(p) for p in binding.context.event_body_poses
                if p.body_id in registry.body_members)


def _endpoint(pose):
    # Capture already normalized this rotation from the same solver frame.
    rotation = quaternion(pose.quaternion_world_xyzw)
    return pose._replace(quaternion_world_xyzw=rotation)


def _step(scene, world, listen, step, opening, closing):
    sources = {f"{a.id}.{e.id}": (_face(a, e), _face(b, e))
               for a, b in zip(opening, closing, strict=True)
               for e in a.spec.elements}
    start = listen(step.start_s)
    stop = listen(step.end_s)
    receivers = {spec.id: (scene.frame.point(x.position),
                           scene.frame.point(y.position))
                 for spec, x, y in zip(scene.microphones, start, stop,
                                       strict=True)}
    rotations = {spec.id: (x.quaternion_xyzw, y.quaternion_xyzw)
                 for spec, x, y in zip(scene.microphones, start, stop,
                                       strict=True)
                 if spec.model.polar_pressure != 1}
    motion = Motion(MappingProxyType(sources), MappingProxyType(receivers),
                    MappingProxyType(rotations))
    current = replace(scene, motion=motion)
    return _Step(opening, MappingProxyType({world: current}))


def _face(member, element):
    pose = member.pose
    return (*pose.apply(element.face_position),
            *quaternion_from_matrix(pose.rotation))


def _world(specs):
    return all(s.parent_id in ("", "world") for s in specs)


def receivers(obs, override, origin):
    if override is not None:
        return _fixed(_required(override))
    specs = _required(obs.microphones)
    if not obs.microphone_frames:
        return _fixed(specs)
    frames = _frames(obs.microphone_frames, len(specs), obs.duration_s)
    return specs, _resolved(specs, frames, origin)


def _required(values):
    specs = _specs(values)
    if not specs:
        raise ValueError("missing microphone evidence")
    return specs


def _fixed(specs):
    if not _world(specs):
        raise ValueError("missing resolved microphone frames")
    return specs, lambda time: tuple(s.pose for s in specs)


def _resolved(specs, frames, origin):
    poses = frames[0].poses
    stationary = all(f.poses == poses for f in frames)
    if stationary and _world(specs):
        return lambda time: poses
    if origin is None:
        raise ValueError("missing absolute observation origin")
    return _sampled(frames, origin)


def _sampled(frames, origin):
    table = {absolute_sample(origin + f.time_s): f.poses for f in frames}
    if len(table) != len(frames):
        raise ValueError("duplicate microphone boundary")

    def listen(time):
        index = absolute_sample(time)
        if index not in table:
            raise ValueError(f"missing microphone boundary at {time}")
        return table[index]

    return listen
