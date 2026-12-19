"""Select and recover the exact solver-input frame for each point step."""
import math

import numpy as np

from .automatic_contact_point_context import BodyPose

_TWISTS = ("body_twist_pre", "body_twist_post")
_INTEGRATION = {"body_role", "body_pose_post", "final_velocity_dt", *_TWISTS}


def _members(registry):
    return sorted(i for i, name in registry.body_members.items()
                  if name != -1)


def select(data, registry):
    """Discard unregistered simulation bodies before sealing the drain."""
    if "body_pose_pre" not in data:
        return
    if registry is None:
        # Bench preview rebinds an existing drain without a body registry.
        return _raw(data)
    frames = data["body_pose_pre"]
    ids = _members(registry)
    bodies = np.asarray(ids, dtype=np.int32)
    data["pose_body"] = bodies
    data["body_pose_pre"] = frames[:, bodies]
    _select_integration(data, bodies)


def _select_integration(data, bodies):
    if "body_role" in data:
        data["body_role"] = data["body_role"][bodies]
        for key in ("body_pose_post", *_TWISTS):
            data[key] = data[key][:, bodies]


def _raw(data):
    if "pose_body" not in data:
        count = data["body_pose_pre"].shape[1]
        data["pose_body"] = np.arange(count, dtype=np.int32)


def validate_track(batch, data, steps):
    if {"body_pose_pre", "pose_body", *_INTEGRATION}.isdisjoint(data):
        return
    if "solve_checksum" not in data:
        raise ValueError("missing pose clock evidence")
    bodies = _ids(data.get("pose_body"))
    frames = data.get("body_pose_pre")
    _layout(frames, (steps, len(bodies), 7), np.float32)
    _transforms(frames)
    _endpoint(batch, bodies)
    _integration(data, steps, len(bodies))


def _integration(data, steps, count):
    if _INTEGRATION.isdisjoint(data):
        return
    _layout(data.get("body_role"), (count,), np.int32)
    _layout(data.get("final_velocity_dt"), (steps,), np.float32)
    dt = data["final_velocity_dt"]
    if not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError("invalid integration timestep")
    _layout(data.get("body_pose_post"), (steps, count, 7), np.float32)
    _transforms(data["body_pose_post"])
    _twists(data, steps, count)


def _twists(data, steps, count):
    for key in _TWISTS:
        _layout(data.get(key), (steps, count, 6), np.float32)
    if not all(np.isfinite(data[k]).all() for k in _TWISTS):
        raise ValueError("non-finite step twists")


def _endpoint(batch, bodies):
    poses = getattr(batch, "event_body_poses", None)
    if poses is None:
        return
    _coverage(poses, bodies)


def _coverage(poses, bodies):
    ids = [pose.body_id for pose in poses]
    if len(set(ids)) != len(ids) or set(bodies).difference(ids):
        raise ValueError("incomplete or duplicate control endpoint poses")


def _transforms(frames):
    if not np.isfinite(frames).all():
        raise ValueError("non-finite step poses")
    norms = np.linalg.norm(frames[:, :, 3:], axis=2)
    if not np.allclose(norms, 1., rtol=1.e-5):
        raise ValueError("invalid step pose rotation")


def _layout(array, shape, dtype):
    if not isinstance(array, np.ndarray):
        raise ValueError("missing step poses")
    if array.shape != shape or array.dtype != dtype:
        raise ValueError("invalid step pose layout")


def _ids(bodies):
    _layout(bodies, (np.size(bodies),), np.int32)
    if np.any(bodies < 0) or np.any(np.diff(bodies) <= 0):
        raise ValueError("invalid step pose inventory")
    return bodies


def _pose(world, body, row):
    x, y, z, *rotation = map(float, row)
    norm = math.hypot(*rotation)
    return BodyPose(world, body, (x, y, z),
                    tuple(value / norm for value in rotation))


def _check_step(binding, step, data):
    index = step.substep_index
    if not 0 <= index < len(binding.clock):
        raise ValueError("unknown pose step")
    if binding.clock[index] is not step:
        raise ValueError("foreign pose step")
    _time(step, data, index)


def _time(step, data, index):
    end = data["substep_time_s"][index]
    if step.end_s != end or abs(end - step.start_s -
                                data["duration_s"][index]) > 1.e-10:
        raise ValueError("pose step clock mismatch")


def step_poses(binding, step):
    """Resolve one owned Step from the frozen binding, never event poses."""
    data = binding.contact_points()
    context = binding.context
    if context is None or "body_pose_pre" not in data:
        raise ValueError("missing step poses, recapture required")
    _check_step(binding, step, data)
    bodies = _members(context.registry)
    _inventory(data, context, bodies)
    frame = data["body_pose_pre"][step.substep_index]
    return tuple(_pose(context.body_world[i], i, row)
                 for i, row in zip(bodies, frame, strict=True)
                 if context.body_world[i] in (-1, context.world))


def _inventory(data, context, bodies):
    if set(bodies).difference(context.body_world):
        raise ValueError("missing pose world")
    if not np.array_equal(data.get("pose_body"), bodies):
        raise ValueError("incomplete step pose inventory")
