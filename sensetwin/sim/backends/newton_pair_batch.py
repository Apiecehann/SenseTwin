"""One pass over Newton rigid contacts for ordered native pair queries."""

import torch
import warp as wp

from .newton_pair_force import PairNormalForce, _NATIVE_READ, solved_contacts


# Leave the sign bit clear for low-bit extraction in signed arithmetic.
_BITS = 31


@wp.func
def _add_matches(
    hits: int,
    base: int,
    env: wp.int64,
    load: float,
    output: wp.array2d(dtype=float),
):
    if env < wp.int64(0):
        return
    remaining = int(hits)
    while remaining != 0:
        bit = remaining & -remaining
        query = base + wp.bit_count(bit - 1)
        wp.atomic_add(output, int(env), query, load)
        remaining = remaining ^ bit


@wp.func
def _reduce_pair(
    a: int,
    b: int,
    force: wp.spatial_vector,
    normal: wp.vec3,
    first: wp.array2d(dtype=int),
    second: wp.array2d(dtype=int),
    world: wp.array(dtype=wp.int64),
    output: wp.array2d(dtype=float),
):
    load = wp.abs(wp.dot(wp.vec3(force[0], force[1], force[2]), normal))
    for i in range(first.shape[0]):
        left = first[i, a]
        hits = (left & second[i, b]) | (first[i, b] & second[i, a])
        # The original torch.where tests first[a] even for reverse hits.
        base = i * _BITS
        _add_matches(hits & left, base, world[a], load, output)
        _add_matches(hits & ~left, base, world[b], load, output)


@wp.func
def _valid_shapes(
    a: int,
    b: int,
    size: int,
    invalid: wp.array(dtype=float),
):
    if wp.max(a, b) >= size:
        wp.atomic_max(invalid, 0, 1.0)
        return False
    return wp.min(a, b) >= 0


@wp.func
def _valid_indices(
    a: int,
    b: int,
    world: wp.array(dtype=wp.int64),
    size: int,
    invalid: wp.array(dtype=float),
):
    if not _valid_shapes(a, b, world.shape[0], invalid):
        return False
    # Check the full-width IDs before narrowing to Warp array indices.
    if wp.max(world[a], world[b]) >= wp.int64(size):
        wp.atomic_max(invalid, 0, 1.0)
        return False
    return True


@wp.kernel(enable_backward=False)
def _scan(
    count: wp.array(dtype=int),
    shape0: wp.array(dtype=int),
    shape1: wp.array(dtype=int),
    normals: wp.array(dtype=wp.vec3),
    forces: wp.array(dtype=wp.spatial_vector),
    first: wp.array2d(dtype=int),
    second: wp.array2d(dtype=int),
    world: wp.array(dtype=wp.int64),
    output: wp.array2d(dtype=float),
    invalid: wp.array(dtype=float),
):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = shape0[i], shape1[i]
    if not _valid_indices(a, b, world, output.shape[0], invalid):
        return
    _reduce_pair(a, b, forces[i], normals[i], first, second, world, output)


def _native(monitor):
    if type(monitor) is not PairNormalForce:
        return False
    return PairNormalForce.read is _NATIVE_READ and "read" not in vars(monitor)


def _compatible(monitor, ref):
    return all(
        (
            monitor.manager is ref.manager,
            monitor.num_envs == ref.num_envs,
            monitor._max_world < ref.num_envs,
            monitor.device == ref.device,
            monitor._layout == ref._layout,
            monitor.first.shape == (len(ref._layout),),
            monitor.second.shape == ref.first.shape,
            monitor.world.shape == ref.first.shape,
            monitor.first.device == ref.first.device,
            monitor.second.device == ref.first.device,
            monitor.world.device == ref.first.device,
        )
    )


def _shared_layout(monitors):
    if not monitors or not all(map(_native, monitors)):
        return False
    return all(_compatible(m, monitors[0]) for m in monitors)


def can_batch(monitors):
    """Automatically batch only native CUDA queries with a common layout."""
    return _shared_layout(monitors) and monitors[0].first.is_cuda


def _pack(masks):
    weights = 1 << torch.arange(
        _BITS, device=masks[0].device, dtype=torch.int32
    )
    words = []
    for start in range(0, len(masks), _BITS):
        rows = torch.stack(masks[start : start + _BITS])
        bits = rows * weights[: len(rows), None]
        words.append(bits.sum(dim=0, dtype=torch.int32))
    return wp.from_torch(torch.stack(words))


class PairNormalForceBatch:
    """Static selectors sharing one reusable [environment, query] sample."""

    def __init__(self, monitors):
        if not _shared_layout(monitors):
            raise ValueError("expected compatible native contact monitors")
        ref = monitors[0]
        self._manager = ref.manager
        device = ref.first.device
        self._device = wp.device_from_torch(device)
        self._stream = None
        self._warp_stream = None
        if device.type == "cuda":
            self._stream = torch.cuda.current_stream(device)
            self._warp_stream = wp.stream_from_torch(self._stream)
        # Later reads may clear this buffer outside inference mode.
        with torch.inference_mode(False):
            self._result = torch.empty(
                (ref.num_envs, len(monitors)),
                device=device,
                dtype=torch.float32,
            )
        self._buffers = [
            _pack([m.first for m in monitors]),
            _pack([m.second for m in monitors]),
            wp.from_torch(ref.world.clone()),
            wp.from_torch(self._result),
        ]

    def read(self):
        """Return a device view valid until the next read."""
        invalid = self._result.new_zeros(1)
        sample = self.read_deferred(invalid)
        if invalid.item():
            raise IndexError("Newton contact shape or world out of range")
        return sample

    def read_deferred(self, invalid: torch.Tensor) -> torch.Tensor:
        """Sample and latch index errors in a one-element float32 device flag.

        Initialize the flag to zero before the first sample and check it
        before publishing any results. The next read reuses the sample.
        """
        if invalid.shape != (1,) or invalid.device != self._result.device:
            raise ValueError("expected one index flag on the query device")
        return self._read_on_stream(invalid)

    def _read_on_stream(self, invalid):
        contacts = solved_contacts(self._manager)
        flag = wp.from_torch(invalid, dtype=wp.float32)
        if self._stream is None:
            return self._sample(contacts, flag)
        caller = torch.cuda.current_stream(self._result.device)
        if caller == self._stream:
            return self._sample(contacts, flag)
        self._stream.wait_stream(caller)
        with torch.cuda.stream(self._stream):
            self._sample(contacts, flag)
        caller.wait_stream(self._stream)
        self._result.record_stream(caller)
        return self._result

    def _sample(self, contacts, flag):
        self._result.zero_()
        capacity = contacts.rigid_contact_max
        if capacity:
            self._launch(contacts, capacity, flag)
        return self._result

    def _launch(self, contacts, capacity, flag):
        arrays = [
            contacts.rigid_contact_count,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            contacts.rigid_contact_normal,
            contacts.force,
        ]
        # Fence both the Newton solve and the next reuse of its buffer.
        if any(a.device != self._device for a in arrays):
            raise ValueError("contact arrays must share the query device")
        if not len(arrays[0]) or min(map(len, arrays[1:])) < capacity:
            raise ValueError("invalid Newton contact buffer capacity")
        with wp.ScopedStream(self._warp_stream, sync_exit=True):
            wp.launch(
                _scan,
                dim=capacity,
                inputs=arrays + self._buffers + [flag],
                device=self._device,
            )
