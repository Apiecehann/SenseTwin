"""Route composed coordinate projections into one deferred output array."""
from __future__ import annotations

from contextvars import ContextVar

import numpy as np

_FINALIZERS = ContextVar("radiation_node_finalizers", default=None)


def begin_finalizers():
    return _FINALIZERS.set([])


def reset_finalizers(token):
    _FINALIZERS.reset(token)


def take_finalizers():
    finalizers = _FINALIZERS.get()
    _FINALIZERS.set([])
    return finalizers


def defer_scatter(target, indices, source):
    """Scatter a composed child after its deferred projection is complete."""
    finalizers = _FINALIZERS.get()
    if finalizers is None or not _active_tasks():
        target[..., indices] = source
        return
    finalizers.append((target, indices, source))


def _active_tasks():
    from .radiation_warp import _BATCH

    return _BATCH.get()


def apply_scales(tasks, scales):
    for task in tasks:
        scale = scales.pop(id(task[5]), None)
        if scale is not None:
            out = task[5]
            out *= scale


def apply_finalizers(finalizers):
    for target, indices, source in finalizers:
        target[..., indices] = source


def has_task(tasks, out):
    return tasks and any(task[5] is out for task in tasks)


def defer_or_apply_scale(out, scale, tasks, scales):
    if has_task(tasks, out):
        scales[id(out)] = scale
    else:
        out *= scale


def require_full(full, aperture):
    if full is None:
        raise ValueError(
            f"spatial mode does not support {type(aperture).__name__}")
    return full


def _count(aperture, frequencies):
    from .radiation_track_effective import _columns

    return _columns(aperture, frequencies)


def _child(aperture, frequencies, receivers, receiver_at, sample_rate,
           track_geometry=None, out=None):
    from .radiation_track import _project_child

    return _project_child(
        aperture, frequencies, receivers, receiver_at, sample_rate,
        track_geometry, out=out)


def _allocate(children, frequencies, receivers, out):
    counts = [_count(child, frequencies) for child in children]
    if out is None and all(count is not None for count in counts):
        out = np.zeros((len(frequencies), len(receivers), sum(counts)),
                       dtype=complex)
    return out, counts


def _concatenated(aperture, frequencies, receivers, receiver_at, sample_rate,
                  track_geometry, children, out):
    out, counts = _allocate(children, frequencies, receivers, out)
    if out is None:
        parts = [_child(child, frequencies, receivers, receiver_at,
                        sample_rate, track_geometry) for child in children]
        from .radiation_track import flush_nodes

        flush_nodes()
        return np.concatenate(parts, axis=-1)
    first = 0
    for child, count in zip(children, counts):
        _child(child, frequencies, receivers, receiver_at, sample_rate,
               track_geometry, out[..., first:first + count])
        first += count
    return out


def boundary(aperture, frequencies, receivers, receiver_at, sample_rate,
             track_geometry=None, out=None):
    return _concatenated(
        aperture, frequencies, receivers, receiver_at, sample_rate,
        track_geometry, (aperture.base, aperture.boundary), out)


def coordinates(aperture, frequencies, receivers, receiver_at, sample_rate,
                track_geometry=None, out=None):
    return _concatenated(
        aperture, frequencies, receivers, receiver_at, sample_rate,
        track_geometry, (*aperture.rigid, aperture.modal), out)


def grouped(aperture, frequencies, receivers, receiver_at, sample_rate,
            track_geometry=None, out=None):
    from .radiation_warp import defer_scatter

    if out is None:
        out = np.zeros((len(frequencies), len(receivers), aperture.size),
                       dtype=complex)
    for indices, each in aperture.groups:
        local = _child(each, frequencies, receivers, receiver_at,
                       sample_rate, track_geometry)
        defer_scatter(out, indices, local)
    return out


def frame(aperture, frequencies, receivers, receiver_at, sample_rate,
          track_geometry=None, out=None):
    from .radiation_track import _project_child, flush_nodes

    local = _project_child(
        aperture.surface, frequencies, receivers, receiver_at, sample_rate,
        track_geometry)
    flush_nodes()
    local = np.einsum("ij,ftj->fti", aperture.inverse, local)
    if out is not None:
        out[...] = local
        return out
    return local
