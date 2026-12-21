"""Device kernels for the latest solved rigid-contact snapshot."""
from __future__ import annotations

import warp as wp


CONTACT_SPECS = (
    ("world", wp.int32, 0), ("shape0", wp.int32, -1),
    ("shape1", wp.int32, -1), ("body0", wp.int32, -1),
    ("body1", wp.int32, -1), ("point0", wp.vec3, 0.0),
    ("point1", wp.vec3, 0.0), ("midpoint", wp.vec3, 0.0),
    ("normal", wp.vec3, 0.0), ("force", wp.vec3, 0.0),
    ("torque", wp.vec3, 0.0),
)
CONTACT_FIELDS = tuple(name for name, _dtype, _fill in CONTACT_SPECS)


@wp.func
def _body_transform(body: int, body_q: wp.array(dtype=wp.transform)):
    if body < 0:
        return wp.transform_identity()
    return body_q[body]


@wp.func
def _contact_world(shape_world: wp.array(dtype=wp.int32), a: int, b: int):
    world = shape_world[a]
    if world < 0:
        world = shape_world[b]
    return world


@wp.func
def _active_contact(i: int, count: int, a: int, b: int, limit: int):
    if i >= count:
        return False
    if wp.min(a, b) < 0:
        return False
    return wp.max(a, b) < limit


def claim_buffer(recorder):
    if recorder.capture_substeps:
        return wp.empty(
            recorder.capacity, dtype=wp.int32, device=recorder.device)
    return None


@wp.func
def _clear_claims(claims: wp.array(dtype=int), i: int):
    if claims:
        claims[i] = 0


@wp.kernel(enable_backward=False)
def capture_latest_contacts(
    capture_sequence: wp.array(dtype=wp.int32),
    count: wp.array(dtype=wp.int32),
    shapes_a: wp.array(dtype=wp.int32),
    shapes_b: wp.array(dtype=wp.int32),
    points_a: wp.array(dtype=wp.vec3),
    points_b: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    forces: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32),
    shape_world: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    out_count: wp.array(dtype=wp.int32),
    claims: wp.array(dtype=wp.int32),
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
    out_body0: wp.array(dtype=wp.int32),
    out_body1: wp.array(dtype=wp.int32),
    out_point0: wp.array(dtype=wp.vec3),
    out_point1: wp.array(dtype=wp.vec3),
    out_midpoint: wp.array(dtype=wp.vec3),
    out_normal: wp.array(dtype=wp.vec3),
    out_force: wp.array(dtype=wp.vec3),
    out_torque: wp.array(dtype=wp.vec3),
):
    """Overwrite the latest view using raw local points and pre-step poses."""
    i = wp.tid()
    _clear_claims(claims, i)
    if i == 0:
        out_count[0] = count[0]
        wp.atomic_add(capture_sequence, 0, 1)
    a = shapes_a[i]
    b = shapes_b[i]
    if not _active_contact(i, count[0], a, b, shape_body.shape[0]):
        out_shape0[i] = -1
        return
    body0 = shape_body[a]
    body1 = shape_body[b]
    transform0 = _body_transform(body0, body_q)
    transform1 = _body_transform(body1, body_q)
    point0 = wp.transform_point(transform0, points_a[i])
    point1 = wp.transform_point(transform1, points_b[i])
    out_world[i] = _contact_world(shape_world, a, b)
    out_shape0[i] = a
    out_shape1[i] = b
    out_body0[i] = body0
    out_body1[i] = body1
    out_point0[i] = point0
    out_point1[i] = point1
    out_midpoint[i] = 0.5 * (point0 + point1)
    out_normal[i] = normals[i]
    out_force[i] = wp.spatial_top(forces[i])
    out_torque[i] = wp.spatial_bottom(forces[i])


@wp.func
def _pack_contact_fields(
    index: int,
    world: wp.array(dtype=wp.int32),
    shape0: wp.array(dtype=wp.int32),
    shape1: wp.array(dtype=wp.int32),
    body0: wp.array(dtype=wp.int32),
    body1: wp.array(dtype=wp.int32),
    point0: wp.array(dtype=wp.vec3),
    point1: wp.array(dtype=wp.vec3),
    midpoint: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3),
    force: wp.array(dtype=wp.vec3),
    torque: wp.array(dtype=wp.vec3),
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
    out_body0: wp.array(dtype=wp.int32),
    out_body1: wp.array(dtype=wp.int32),
    out_point0: wp.array(dtype=wp.vec3),
    out_point1: wp.array(dtype=wp.vec3),
    out_midpoint: wp.array(dtype=wp.vec3),
    out_normal: wp.array(dtype=wp.vec3),
    out_force: wp.array(dtype=wp.vec3),
    out_torque: wp.array(dtype=wp.vec3),
):
    out_world[index] = world[index]
    out_shape0[index] = shape0[index]
    out_shape1[index] = shape1[index]
    out_body0[index] = body0[index]
    out_body1[index] = body1[index]
    out_point0[index] = point0[index]
    out_point1[index] = point1[index]
    out_midpoint[index] = midpoint[index]
    out_normal[index] = normal[index]
    out_force[index] = force[index]
    out_torque[index] = torque[index]


@wp.kernel(enable_backward=False)
def pack_latest_contacts(
    count: wp.array(dtype=wp.int32),
    sequence: wp.array(dtype=wp.int32),
    body_count: int,
    contact_q: wp.array(dtype=wp.transform),
    event_q: wp.array(dtype=wp.transform),
    out_count: wp.array(dtype=wp.int32),
    out_sequence: wp.array(dtype=wp.int32),
    out_contact_q: wp.array(dtype=wp.transform),
    out_event_q: wp.array(dtype=wp.transform),
    world: wp.array(dtype=wp.int32),
    shape0: wp.array(dtype=wp.int32),
    shape1: wp.array(dtype=wp.int32),
    body0: wp.array(dtype=wp.int32),
    body1: wp.array(dtype=wp.int32),
    point0: wp.array(dtype=wp.vec3),
    point1: wp.array(dtype=wp.vec3),
    midpoint: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3),
    force: wp.array(dtype=wp.vec3),
    torque: wp.array(dtype=wp.vec3),
    out_world: wp.array(dtype=wp.int32),
    out_shape0: wp.array(dtype=wp.int32),
    out_shape1: wp.array(dtype=wp.int32),
    out_body0: wp.array(dtype=wp.int32),
    out_body1: wp.array(dtype=wp.int32),
    out_point0: wp.array(dtype=wp.vec3),
    out_point1: wp.array(dtype=wp.vec3),
    out_midpoint: wp.array(dtype=wp.vec3),
    out_normal: wp.array(dtype=wp.vec3),
    out_force: wp.array(dtype=wp.vec3),
    out_torque: wp.array(dtype=wp.vec3),
):
    """Pack one drain into contiguous typed device staging."""
    i = wp.tid()
    if i == 0:
        out_count[0] = count[0]
        out_sequence[0] = sequence[0]
    if i < body_count:
        out_contact_q[i] = contact_q[i]
        out_event_q[i] = event_q[i]
    else:
        _pack_contact_fields(
            i - body_count, world, shape0, shape1, body0, body1,
            point0, point1, midpoint, normal, force, torque,
            out_world, out_shape0, out_shape1, out_body0, out_body1,
            out_point0, out_point1, out_midpoint, out_normal,
            out_force, out_torque,
        )


def close_staging(staging):
    if staging is None:
        return
    wp.synchronize()
    staging.device_arrays.clear()
    staging.host_arrays.clear()
    staging.device_buffer = None
    staging.host_buffer = None
    staging._drain_streams.clear()


def check_drain_capture(device):
    if device.is_capturing:
        raise RuntimeError(
            "contact snapshot drain cannot run during capture")


def _staging_specs(body_count, capacity):
    yield "count", wp.int32, 1
    yield "sequence", wp.int32, 1
    yield "contact_q", wp.transform, body_count
    yield "event_q", wp.transform, body_count
    for name, dtype, _fill in CONTACT_SPECS:
        yield name, dtype, capacity


def _typed_views(buffer, specs, torch):
    views = {}
    offset = 0
    for name, dtype, count in specs:
        width = wp.types.type_size_in_bytes(dtype) // 4
        values = buffer[offset:offset + width * count]
        if dtype is not wp.int32:
            values = values.view(torch.float32).view(count, -1)
        views[name] = values
        offset += width * count
    return views


class PinnedContactStaging:
    """Own contiguous device and pinned host storage for one CUDA drain."""

    def __init__(self, device, capacity, body_count):
        import torch

        self._torch = torch
        self.device = wp.get_device(device)
        self.capacity = capacity
        self.body_count = body_count
        self._drain_streams = {}
        specs = tuple(_staging_specs(body_count, capacity))
        units = sum(wp.types.type_size_in_bytes(dtype) // 4 * count
                    for _name, dtype, count in specs)
        self.device_buffer = torch.empty(
            units, dtype=torch.int32, device=torch.device(str(device)))
        self.host_buffer = torch.empty(
            units, dtype=torch.int32, pin_memory=True)
        device_views = _typed_views(self.device_buffer, specs, torch)
        host_views = _typed_views(self.host_buffer, specs, torch)
        self.device_arrays = {
            name: wp.from_torch(device_views[name], dtype=dtype)
            for name, dtype, _count in specs
        }
        self.host_arrays = {
            name: view.numpy() for name, view in host_views.items()
        }

    def drain(self, count, arrays, sequence, contact_q, event_q, stream):
        packed = self.device_arrays
        inputs = [
            count, sequence, self.body_count, contact_q, event_q,
            packed["count"], packed["sequence"], packed["contact_q"],
            packed["event_q"],
            *(arrays[name] for name in CONTACT_FIELDS),
            *(packed[name] for name in CONTACT_FIELDS),
        ]
        wp.launch(
            pack_latest_contacts, dim=self.capacity + self.body_count,
            inputs=inputs, device=self.device,
        )
        torch_stream = wp.stream_to_torch(stream)
        # Keep the stream alive until the pinned host buffer is released.
        self._drain_streams[torch_stream.cuda_stream] = torch_stream
        with self._torch.cuda.stream(torch_stream):
            self.host_buffer.copy_(self.device_buffer, non_blocking=True)
        wp.synchronize_stream(stream)
        return self.host_arrays
