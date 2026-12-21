"""Build one complete world for the detached point renderer."""

from dataclasses import replace

from . import automatic_contact_point_motion as measured
from .automatic_contact_bearings import prepare, bearing_scene
from .automatic_contact_pose_track import step_poses
from .automatic_contact_point_stream import render_point_interval
from .automatic_contact_poses import _frame, _member_poses
from .newton_contact import GroupFrame
from .pbr_engine.core.acoustic_frame import AcousticFrame
from .pbr_engine.physics.graph.component_cache import ComponentBuildCache
from .pbr_engine.physics.group.auto_statics import coherent_window
from .pbr_engine.physics.group.external import active_supports
from .pbr_engine.physics.group.model import ObjectPose
from .pbr_engine.physics.group.plan import compile_group_plan
from .pbr_engine.render.listener import _frames, _specs


def render_measured_interval(batch, observation, *, previous=None,
                             confirmations=None, microphones=None,
                             component_cache=None, observation_start_s=None,
                             bearing_meshes=None, reconstruct=None):
    """Render independent members with exact solver inputs on every step.

    Optional bearing meshes follow each member's measured opening pose.
    Supply the absolute observation origin for moving microphone frames.
    World-fixed diagnostic microphones override the observed readout.
    """
    bindings = observation.point_bindings
    if not bindings:
        raise ValueError("missing core point bindings")
    context = _context(bindings[0])
    frame = context.policy.group_frame or GroupFrame()
    _coordinates(observation, frame)
    measured.independent_members(observation)
    objects = tuple(replace(m, pose=ObjectPose())
                    for m in observation.group_objects)
    _, shapes = _inventory(context, objects)
    specs, listen = measured.receivers(observation, microphones,
                                       observation_start_s)
    place = _placements(context, frame, shapes, objects)
    objects, owners = prepare(objects, shapes, bindings, frame,
                              bearing_meshes, place)
    plan = _compile(observation, objects, component_cache)
    scene = bearing_scene(plan, frame, shapes, specs, owners)
    scenes = {context.world: scene}
    track = measured.trajectory(
        scene, _placements(context, frame, shapes, objects), listen)
    if previous is not None:
        _same_world(previous.normals.binding.context, context)
        _continue(previous.normals.scenes, scenes)
    return render_point_interval(batch, observation, scenes, previous=previous,
                                 confirmations=confirmations, trajectory=track,
                                 reconstruct=reconstruct)


def _placements(first, frame, expected, objects):
    def place(binding):
        context = _context(binding)
        _same_world(first, context)
        registry, shapes = _inventory(context, objects)
        if shapes != expected:
            raise ValueError("changed shape ownership")
        return (_place(objects, context, registry, frame, p)
                for p in measured.poses(binding, registry))

    return place


def render_observed_interval(batch, observation, *, previous=None,
                             confirmations=None, microphones=None,
                             component_cache=None, observation_start_s=None,
                             bearing_meshes=None, reconstruct=None):
    """Render the selected world from its own applied capture evidence.

    Supply the absolute observation origin for local constraint records.
    Explicit microphones select a separate stationary diagnostic readout.
    Optional bearing_meshes maps shape IDs to aligned BearingMesh assets.
    Pass the last accepted step to continue, or None to start at rest.
    """
    scenes = observed_scenes(
        observation, component_cache=component_cache, microphones=microphones,
        observation_start_s=observation_start_s, bearing_meshes=bearing_meshes)
    if previous is not None:
        _same_world(previous.normals.binding.context,
                    observation.point_bindings[0].context)
        _continue(previous.normals.scenes, scenes)
    return render_point_interval(batch, observation, scenes, previous=previous,
                                 confirmations=confirmations,
                                 reconstruct=reconstruct)


def observed_scenes(observation, *, microphones=None, component_cache=None,
                    observation_start_s=None, bearing_meshes=None):
    """Compile all connected components including disconnected quiet ones."""
    bindings = observation.point_bindings
    if not bindings:
        raise ValueError("missing core point bindings")
    context = _context(bindings[0])
    frame = context.policy.group_frame or GroupFrame()
    _coordinates(observation, frame)
    microphones = _receivers(observation, microphones)
    objects, shapes = _stationary(observation.group_objects, bindings, frame)
    _constraints(observation, observation_start_s)
    objects, owners = prepare(objects, shapes, bindings, frame, bearing_meshes)
    plan = _compile(observation, objects, component_cache)
    scene = bearing_scene(plan, frame, shapes, microphones, owners)
    return {context.world: scene}


def _coordinates(obs, frame):
    expected = AcousticFrame.from_record(frame)
    if obs.acoustic_frame is not None and obs.acoustic_frame != expected:
        raise ValueError("inconsistent acoustic frame")


def _receivers(obs, override):
    if override is not None:
        return _specs(override)
    specs = _specs(obs.microphones)
    if not obs.microphone_frames:
        return specs
    return _resolved(specs, obs)


def _resolved(specs, obs):
    frames = _frames(obs.microphone_frames, len(specs), obs.duration_s)
    poses = frames[0].poses
    if any(frame.poses != poses for frame in frames):
        raise ValueError("expected stationary world microphones")
    return tuple(replace(spec, pose=pose, parent_id="")
                 for spec, pose in zip(specs, poses, strict=True))


def _context(binding):
    if binding.context is None or not binding.clock:
        raise ValueError("missing frozen context or substeps")
    return binding.context


def _stationary(objects, bindings, frame):
    first = _context(bindings[0])
    opening = _located(objects, first, frame, bindings[0])
    for binding in bindings[1:]:
        if opening != _located(objects, first, frame, binding):
            raise ValueError(
                f"capture {binding.sample_index} changed member placement")
    return opening


def _located(objects, first, frame, binding):
    try:
        context = _context(binding)
        _same_world(first, context)
        return _placement(objects, binding, frame)
    except ValueError as exc:
        raise ValueError(f"capture {binding.sample_index} {exc}") from exc


def _same_world(first, context):
    if first.world != context.world or first.policy != context.policy:
        raise ValueError("changed capture world or policy")
    if first.registry != context.registry:
        raise ValueError("changed identity registry")


def _placement(objects, binding, frame):
    context = binding.context
    registry, shapes = _inventory(context, objects)
    current = _opening(binding, objects, registry, frame)
    final = _place(objects, context, registry, frame, context.event_body_poses)
    if current != final:
        raise ValueError("moving members within capture")
    return current, shapes


def _inventory(context, objects):
    registry = _local_registry(context)
    names = {item.id for item in objects}
    if not names or names != set(registry.body_members.values()):
        raise ValueError("incomplete acoustic member inventory")
    return registry, _shapes(context, registry)


def _opening(binding, objects, registry, frame):
    context = binding.context
    if "body_pose_pre" not in binding.contact_points():
        return _place(objects, context, registry, frame,
                      context.contact_body_poses)
    frames = (_place(objects, context, registry, frame,
                     step_poses(binding, step)) for step in binding.clock)
    opening = next(frames)
    if any(value != opening for value in frames):
        raise ValueError("moving members within capture")
    return opening


def _belongs(worlds, index, world):
    if index not in worlds:
        raise ValueError(f"missing world for identity {index}")
    return worlds[index] in (-1, world)


def _local_registry(context):
    registry = context.registry
    bodies = {i: name for i, name in registry.body_members.items()
              if name != -1 and _belongs(context.body_world, i, context.world)}
    transforms = {name: registry.body_to_member[name]
                  for name in bodies.values()}
    if len(transforms) != len(bodies):
        raise ValueError("ambiguous member ownership")
    return replace(registry, body_members=bodies, body_to_member=transforms)


def _shapes(context, registry):
    shapes = {i: name for i, name in registry.shape_members.items()
              if _belongs(context.shape_world, i, context.world)}
    for index, member in shapes.items():
        body = context.shape_body.get(index)
        if registry.body_members.get(body) != member:
            raise ValueError(f"inconsistent shape ownership for {index}")
    return shapes


def _place(objects, context, registry, frame, poses):
    selected = tuple(p for p in poses if p.body_id in registry.body_members)
    if any(p.world != context.body_world[p.body_id] for p in selected):
        raise ValueError("inconsistent body pose world")
    if len(selected) != len(registry.body_members):
        raise ValueError("missing or duplicate member poses")
    snapshot = replace(context, event_body_poses=selected)
    placed = _member_poses(0., snapshot, registry, frame)
    return _frame({pose.member_id: pose for pose in placed}, objects)


def _constraints(obs, origin):
    rows = (*obs.group_holds, *obs.group_supports)
    loads = (*obs.group_preloads, *obs.group_support_preloads)
    if not rows and not loads:
        return
    if origin is None:
        raise ValueError("missing absolute observation origin")
    start = obs.point_bindings[0].clock[0].start_s - origin
    stop = obs.point_bindings[-1].clock[-1].end_s - origin
    _coverage(obs, start, stop, rows)
    coherent_window(loads, start)


def _coverage(obs, start, stop, records):
    if start < -1.e-12 or stop > obs.duration_s + 1.e-12:
        raise ValueError("point span outside observation")
    if active_supports(records, start, stop) != records:
        raise ValueError("partial constraint coverage")
    _contacts(obs)
    _supports(obs)


def _contacts(obs):
    expected = {_pair(item) for item in obs.group_holds}
    if expected != {_pair(item) for item in obs.group_preloads}:
        raise ValueError("missing or foreign contact preload")


def _pair(item):
    return tuple(sorted((item.port_a, item.port_b)))


def _supports(obs):
    expected = {item.port for item in obs.group_supports}
    if expected != {item.port for item in obs.group_support_preloads}:
        raise ValueError("missing or foreign support preload")
    names = {item.id for item in obs.group_objects}
    if any(port.partition(".")[0] not in names for port in expected):
        raise ValueError("unknown support member")


def _compile(obs, objects, cache):
    if cache is None:
        cache = ComponentBuildCache(cache_assemblies=True)
    return compile_group_plan(
        objects, obs.group_holds, loads=obs.group_loads,
        preloads=obs.group_preloads, supports=obs.group_supports,
        support_preloads=obs.group_support_preloads, friction=obs.contact_mu,
        auto_measured=True, validate_geometry=False, component_cache=cache)


def _continue(previous, scenes):
    if previous.keys() != scenes.keys():
        raise ValueError("changed world inventory")
    if any(_identity(previous[w]) != _identity(s) for w, s in scenes.items()):
        raise ValueError("changed member placement or shape ownership")


def _identity(scene):
    poses = {m.id: m.pose for g in scene.plan.groups for m in g.group.members}
    return poses, scene.shape_members
