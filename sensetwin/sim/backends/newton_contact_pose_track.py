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
