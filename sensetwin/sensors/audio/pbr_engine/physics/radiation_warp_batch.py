"""Packed FP64 CUDA execution for window-level ragged gain batches."""
from __future__ import annotations

from time import perf_counter

import numpy as np

from ..core.constants import C_AIR, PI
from .radiation_budget import Budget
from .radiation_batch_cache import _CACHE, dynamic_payload, window_key
from .radiation_batch_layout import META_COLUMNS as _META_COLUMNS, _Layout
from .radiation_warp_context import ensure_warp_context

_NODE_BLOCK = 64


def _counts(task):
    blocks = (task.nodes + _NODE_BLOCK - 1) // _NODE_BLOCK
    return (blocks, task.frequencies.size * task.samples
            * task.rows * blocks, task.frequencies.size * task.samples
            * task.rows, task.nodes * task.samples)


def _task_offsets(task, cursor):
    offsets = [cursor]
    if task.distances is not None:
        sizes = [task.nodes * task.samples]
        sizes += [len(task.frequencies), task.nodes,
                  task.modes.size, task.modes.size]
        offsets.extend(offsets[-1] + size for size in sizes)
        return offsets
    sizes = [task.nodes * 3, task.samples * 3, task.samples]
    offsets.extend(offsets[-1] + size for size in sizes)
    offsets[-1] += (-offsets[-1]) % 7
    sizes = []
    sizes += [7 if task.track is None else task.track.size,
              len(task.frequencies), task.nodes,
              task.modes.size, task.modes.size]
    offsets.extend(offsets[-1] + size for size in sizes)
    return offsets


def _layout(tasks):
    rows, blocks, geometry, partial, output = [], [0], [0], [0], [0]
    cursor = 0
    has_geometry = any(task.geometry_kind for task in tasks)
    for task in tasks:
        block_count, partial_count, output_count, geometry_count = _counts(task)
        row = [task.nodes, task.samples, len(task.frequencies), task.rows,
               block_count, int(task.mode_kind == "frequency")]
        offsets = _task_offsets(task, cursor)
        # Direct distances occupy column 6; other geometry columns follow.
        if task.distances is not None:
            row += [offsets[0], offsets[1], offsets[2], offsets[3],
                    -1, -1, -1, -1, 0, 0, offsets[4]]
        else:
            row += [geometry[-1], offsets[4], offsets[5], offsets[6],
                    offsets[0], offsets[1], offsets[2], offsets[3] // 7,
                    task.geometry_kind, 0,
                    offsets[7]]
        if task.track is not None:
            row[15] = len(task.track)
        rows.append(row)
        cursor = offsets[-1]
        blocks.append(blocks[-1] + task.samples * block_count)
        geometry.append(geometry[-1] + geometry_count)
        partial.append(partial[-1] + partial_count)
        output.append(output[-1] + output_count)
    meta = np.asarray(rows, dtype=np.int32).reshape(len(tasks), _META_COLUMNS)
    int_bytes = (meta.nbytes + 4 * (len(blocks) + len(geometry)
                                  + len(partial) + len(output)))
    total = cursor + 3 * len(tasks)
    float_bytes = 8 * (total + (-total) % 7)
    device = float_bytes + int_bytes + 16 * output[-1] + 16 * partial[-1]
    if has_geometry:
        device += 8 * geometry[-1]
    Budget(host=2 * float_bytes + int_bytes, device=device).checked()
    return _Layout(meta, np.asarray(blocks, dtype=np.int32),
                   np.asarray(geometry, dtype=np.int32),
                   np.asarray(partial, dtype=np.int32),
                   np.asarray(output, dtype=np.int32), float_bytes,
                   int_bytes, output[-1], partial[-1], geometry[-1],
                   blocks[-1], has_geometry)


def _task_values(task, cursor):
    if task.distances is not None:
        geometry = [task.distances]
    else:
        padding = _task_offsets(task, cursor)[3] - (
            cursor + task.nodes * 3 + task.samples * 3 + task.samples)
        track = (np.zeros((1, 7)) if task.track is None else task.track)
        geometry = [task.points, task.receivers, task.times,
                    np.zeros(padding), track]
    return geometry + [task.frequencies, task.weights,
                       task.modes.real, task.modes.imag]


def _pack(tasks, layout):
    parts = []
    cursor = 0
    for task in tasks:
        parts.extend(np.ascontiguousarray(value, dtype=np.float64).reshape(-1)
                     for value in _task_values(task, cursor))
        cursor = _task_offsets(task, cursor)[-1]
    count = sum(part.size for part in parts)
    total = count + 3 * len(tasks)
    parts.append(np.zeros((-total) % 7, dtype=np.float64))
    parts.append(np.asarray([
        value for task in tasks for value in (
            task.sample_rate, task.minimum_distance, task.ratio)],
        dtype=np.float64))
    values = np.concatenate(parts) if parts else np.empty(0)
    return values, _metadata(layout)


def _metadata(layout):
    metadata = np.concatenate([
        layout.task_meta.reshape(-1), layout.block_offsets,
        layout.geometry_offsets, layout.partial_offsets, layout.output_offsets])
    return np.ascontiguousarray(metadata, dtype=np.int32)


def _upload(torch, host, dtype, device):
    return torch.from_numpy(host).to(device=device, dtype=dtype)


def _payload_bytes(host, dynamic, hit):
    if not hit:
        return host.nbytes
    return 0 if dynamic is None else dynamic.nbytes


def _cached_upload(torch, device, cache, key, host, dynamic, destinations):
    cached = cache.get(key)
    if cached is None:
        values = _upload(torch, host, torch.float64, device)
        cache.put(key, values)
        return values, 0, 1
    # Parallel channels may share the key but never the mutable input buffer.
    values = cached.clone()
    if dynamic is None or not destinations:
        return values, 1, 0
    uploaded = _upload(torch, dynamic, torch.float64, device)
    source = 0
    for target, count in destinations:
        values[target:target + count].copy_(uploaded[source:source + count])
        source += count
    return values, 1, 0


def _warp_view(wp, tensor):
    dtype = wp.float64 if tensor.element_size() == 8 else wp.int32
    return wp.from_torch(tensor, dtype=dtype)


def _launch(wp, torch, kernels, device, layout, values, metadata, geometry,
            partial, output):
    offsets = _metadata_views(wp, metadata, len(layout.task_meta))
    arrays = dict(task_meta=offsets[0], block_offsets=offsets[1],
                  geometry_offsets=offsets[2], partial_offsets=offsets[3],
                  output_offsets=offsets[4])
    points = _warp_view(wp, values)
    receivers = _warp_view(wp, values)
    times = _warp_view(wp, values)
    tracks = _warp_view(wp, values.view(-1, 7))
    frequency = _warp_view(wp, values)
    weight = _warp_view(wp, values)
    mode_real = _warp_view(wp, values)
    mode_imag = _warp_view(wp, values)
    scalar_start = values.numel() - 3 * len(layout.task_meta)
    scalars = _warp_view(wp, values[scalar_start:])
    distance = _warp_view(wp, geometry if layout.has_geometry else values)
    partial_real = _warp_view(wp, partial[:layout.partial_count])
    partial_imag = _warp_view(wp, partial[layout.partial_count:])
    out_real = _warp_view(wp, output)
    out_imag = _warp_view(wp, output[layout.output_count:])
    launches = 0
    stream = torch.cuda.current_stream(device)
    ensure_warp_context(wp, device.index)
    with wp.ScopedStream(wp.stream_from_torch(stream),
                         sync_enter=False, sync_exit=False):
        if layout.has_geometry and layout.geometry_count:
            wp.launch(kernels.prepare_geometry, dim=layout.geometry_count,
                      inputs=[points, receivers, times, tracks,
                               distance,
                              arrays["task_meta"], arrays["geometry_offsets"],
                              scalars], device=f"cuda:{device.index}")
            launches += 1
        if layout.block_count:
            wp.launch(kernels.accumulate_partials, dim=layout.block_count,
                      inputs=[values, distance, frequency, weight,
                              mode_real, mode_imag,
                              partial_real, partial_imag, arrays["task_meta"],
                              arrays["block_offsets"],
                              arrays["partial_offsets"], 2.0 * PI / C_AIR],
                      device=f"cuda:{device.index}")
            launches += 1
        if layout.output_count:
            wp.launch(kernels.reduce_partials, dim=layout.output_count,
                      inputs=[partial_real, partial_imag, out_real, out_imag,
                              arrays["task_meta"], arrays["output_offsets"],
                              arrays["partial_offsets"]],
                      device=f"cuda:{device.index}")
            launches += 1
    return launches


def _metadata_views(wp, metadata, task_count):
    first = task_count * _META_COLUMNS
    task = metadata[:first].view(task_count, _META_COLUMNS)
    views = [_warp_view(wp, task)]
    for offset in (first, first + task_count + 1,
                   first + 2 * (task_count + 1),
                   first + 3 * (task_count + 1)):
        views.append(_warp_view(
            wp, metadata[offset:offset + task_count + 1]))
    return views


def _split_output(tasks, flat):
    count = flat.size // 2
    values = flat[:count] + 1j * flat[count:]
    if not np.all(np.isfinite(values)):
        raise ValueError("batch propagation geometry is invalid")
    result = []
    for task in tasks:
        size = int(np.prod(task.shape))
        result.append(values[:size].reshape(task.shape))
        values = values[size:]
    return result


def _run_window(tasks):
    from . import radiation_batch_kernels as kernels
    from .radiation_device import _load_runtime
    layout = _layout(tasks)
    if not layout.output_count:
        values = [np.zeros(task.shape, dtype=np.complex128) for task in tasks]
        return values, dict(launch_count=0, h2d_count=0, d2h_count=0,
                            h2d_bytes=0, cache_hits=0, cache_misses=0,
                            cache_entries=0, cache_bytes=0,
                            cache_evictions=0)
    torch, wp = _load_runtime()[:2]
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        key = window_key(tasks, layout, device.index)
        working_bytes = (layout.float_bytes + layout.int_bytes
                         + 16 * layout.output_count + 16 * layout.partial_count
                         + (8 * layout.geometry_count
                            if layout.has_geometry else 0))
        cached = _CACHE.get(key)
        protected = key if cached is not None else None
        _CACHE.reserve(working_bytes, protected=protected)
        destinations = []
        if cached is None:
            host_values, host_metadata = _pack(tasks, layout)
            dynamic = None
        else:
            host_values = None
            host_metadata = _metadata(layout)
            dynamic, destinations = dynamic_payload(tasks, layout)
        transfer_started = perf_counter()
        values, hit, miss = _cached_upload(
            torch, device, _CACHE, key, host_values, dynamic, destinations)
        metadata = _upload(torch, host_metadata, torch.int32, device)
        h2d_ms = (perf_counter() - transfer_started) * 1e3
        payload_bytes = _payload_bytes(host_values, dynamic, hit)
        h2d_bytes = payload_bytes + host_metadata.nbytes
        geometry = (torch.empty(
            layout.geometry_count, dtype=torch.float64, device=device)
            if layout.has_geometry else None)
        partial = torch.empty(2 * layout.partial_count, dtype=torch.float64,
                              device=device)
        output = torch.empty(2 * layout.output_count, dtype=torch.float64,
                             device=device)
        kernel_started = perf_counter()
        launches = _launch(
            wp, torch, kernels, device, layout, values, metadata,
            geometry, partial, output)
        torch.cuda.current_stream(device).synchronize()
        kernel_ms = (perf_counter() - kernel_started) * 1e3
        copy_started = perf_counter()
        flat = output.cpu().numpy()
        d2h_ms = (perf_counter() - copy_started) * 1e3
    result = _split_output(tasks, flat)
    h2d_count = 2 if not hit or (dynamic is not None and destinations) else 1
    metrics = dict(launch_count=launches, h2d_count=h2d_count, d2h_count=1,
                   h2d_ms=h2d_ms, kernel_ms=kernel_ms, d2h_ms=d2h_ms,
                   host_bytes=payload_bytes + host_metadata.nbytes,
                   h2d_bytes=h2d_bytes, device_bytes=working_bytes,
                   cache_hits=hit, cache_misses=miss,
                   cache_entries=_CACHE.stats["entries"],
                   cache_bytes=_CACHE.stats["bytes"],
                   cache_evictions=_CACHE.stats["evictions"],
                   elements=layout.block_count * _NODE_BLOCK)
    return result, metrics
