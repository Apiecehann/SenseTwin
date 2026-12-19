"""Keep solver input frames on the same device clock as point arms."""
import warp as wp


@wp.kernel
def _record(step: wp.array(dtype=int), poses: wp.array(dtype=wp.transform),
            frames: wp.array2d(dtype=wp.transform)):
    body = wp.tid()
    index = step[0]
    if index < frames.shape[0]:
        frames[index, body] = poses[body]


def allocate(owner, count):
    if not owner.capture_substeps or not count:
        return None
    return wp.zeros((owner.occupancy_substep_capacity, count),
                    dtype=wp.transform, device=owner.device)


def record(owner, poses):
    count = poses.shape[0]
    if owner._frames is None:
        owner._frames = allocate(owner, count)
    if not count:
        return
    _check_count(owner._frames, count)
    wp.launch(_record, dim=count, device=owner.device,
              inputs=[owner.current_substep, poses, owner._frames])


def _check_count(frames, count):
    if frames.shape[1] != count:
        raise ValueError("changed Newton pose inventory")


def drain(frames, steps, evidence):
    if steps and frames is not None:
        evidence["body_pose_pre"] = frames[:steps].numpy().copy()


@wp.struct
class Endpoint:
    dt: float
    after: wp.transform
    opening: wp.spatial_vector
    closing: wp.spatial_vector


@wp.kernel
def _observe(
    step: wp.array(dtype=int), dt: wp.array(dtype=float),
    pose: wp.array(dtype=wp.transform),
    before: wp.array(dtype=wp.spatial_vector),
    after: wp.array(dtype=wp.spatial_vector),
    frames: wp.array2d(dtype=Endpoint),
):
    body = wp.tid()
    i = step[0]
    if i < frames.shape[0]:
        frames[i, body] = Endpoint(
            dt[0], pose[body], before[body], after[body])


def endpoints(owner, model):
    if owner._frames is None or not hasattr(model, "joint_child"):
        return None
    frames = wp.zeros(owner._frames.shape, dtype=Endpoint,
                      device=owner.device)
    return frames, _roles(model)


def _roles(model):
    import numpy as np
    from newton import BodyFlags, JointType

    roles = np.zeros(model.body_count, np.int32)
    flags = model.body_flags.numpy()
    children = model.joint_child.numpy()
    root = model.joint_parent.numpy() == -1
    unique = np.bincount(children, minlength=model.body_count) == 1
    kind = model.joint_type.numpy()
    fixed = children[root & (kind == JointType.FIXED)]
    roles[fixed] = -1
    free = children[root & (kind == JointType.FREE)]
    dynamic = flags == BodyFlags.DYNAMIC
    centered = (model.body_com.numpy() == 0).all(axis=1)
    roles[free] = (dynamic & centered)[free]
    roles[free[flags[free] == BodyFlags.KINEMATIC]] = -1
    roles[~unique] = 0
    return roles


def observe(owner, before, after, view):
    if owner._endpoints is None or after is None:
        return
    frames, _ = owner._endpoints
    if getattr(view.final_velocity_dt, "shape", None) != (1,):
        return
    wp.launch(_observe, dim=frames.shape[1], device=owner.device,
              inputs=[owner.current_substep, view.final_velocity_dt,
                      after.body_q, before.body_qd, after.body_qd, frames])


def collect(owner, steps, evidence):
    if owner._endpoints is None or not steps:
        return
    frames, roles = owner._endpoints
    rows = frames[:steps].numpy().copy()
    if not rows["dt"].all():
        return
    evidence.update(body_role=roles.copy(),
                    final_velocity_dt=rows["dt"][:, 0],
                    body_pose_post=rows["after"],
                    body_twist_pre=rows["opening"],
                    body_twist_post=rows["closing"])
