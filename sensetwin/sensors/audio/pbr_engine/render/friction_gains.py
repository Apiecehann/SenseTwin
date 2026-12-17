"""Listener-gain preparation and window-level batch materialization."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..core.constants import SR
from .friction_windows import window_for_span
from .listener import active_listener, listener_gain, listener_gain_track
from .windows import (
    _window_poses, _window_source, constant_source, receiver_sampler,
)


@dataclass
class _BatchGains:
    window: object
    output: np.ndarray
    tasks: tuple
    parts: tuple = ()
    copies: tuple = ()

    def materialize(self):
        for source, target in self.copies:
            target[...] = source
        for part in self.parts:
            self.output += part
        self.output *= self.window.bank.radiation_source.base.scale[:, None]
        real, imag = self.window.trim_gains(
            self.output.real, self.output.imag)
        return real, imag, self.window.count


def prepare_window_gains(bank, start, stop, offset, margin: int = 0):
    """Prepare one serial gain tuple or a deferred ragged-batch request."""
    if not len(bank.frequency_hz):
        return np.zeros(0), np.zeros(0), 0
    listener = active_listener.get()
    source = _batch_source(listener, bank)
    if source is None:
        return local_gains(bank, start, stop, offset, margin)
    window = window_for_span(bank, start, stop, margin, offset, listener)
    source = window.bank.radiation_source
    from ..physics.posed_radiation import PosedRadiationSource

    output = np.zeros((len(bank.frequency_hz), window.geometry_count),
                      dtype=complex)
    context = window.listener_context()
    tasks = _posed_gain_tasks(
        source, context.positions, receiver_sampler(context), SR, output)
    if tasks is None:
        raise RuntimeError(
            "listener gain batch backend=warp device=cuda unsupported; "
            "reason=posed geometry or surface layout cannot be batched")
    if isinstance(tasks, tuple):
        local, parts, copies = tasks
    else:
        local, parts, copies = tasks, (), ()
    for task in local:
        task["name"] = f"{task.get('name', 'source')}/mic:{listener.spec.id}"
    return _BatchGains(
        window, output, tuple(local), tuple(parts), tuple(copies))


def _batch_source(listener, bank):
    if listener is None or not hasattr(listener, "positions"):
        return None
    if _fixed_or_ineligible(listener, bank):
        return None
    return bank.radiation_source


def _fixed_or_ineligible(listener, bank):
    if fixed_listener_source(bank):
        return True
    return not _eligible_source(listener, bank.radiation_source)


def _eligible_source(listener, source):
    from ..physics.posed_radiation import PosedRadiationSource

    return isinstance(source, PosedRadiationSource)


def materialize_window_gains(requests):
    """Submit each window's bank requests together, preserving input order."""
    from .friction_gain_values import materialize_window_gains_with_values

    return materialize_window_gains_with_values(requests)


def _posed_gain_tasks(source, positions, receiver_at, sample_rate, out):
    from ..physics.posed_radiation import (
        _track_positions, _track_sampler,
    )
    from ..physics.posed_radiation_geometry import _positions
    from ..physics.radiation_utils import receiver_is_fixed

    positions = _track_positions(positions)
    _track_sampler(receiver_at, sample_rate)
    if receiver_is_fixed(positions):
        if any(len(pose) != len(positions) for pose in source.poses):
            return None
        from .friction_fixed_gains import fixed_posed_gain_tasks

        return fixed_posed_gain_tasks(
            source, positions, receiver_at, sample_rate, out)
    times = np.arange(len(positions), dtype=float) / sample_rate
    world = _positions(receiver_at(times), "receiver")
    plans = _component_plans(source, positions, times, world, sample_rate)
    if plans is None:
        return None
    return _batch_component_tasks(source, plans, receiver_at, out)


def _component_plans(source, positions, times, world, sample_rate):
    from ..physics.posed_geometry import _TrackGeometry

    plans = []
    components = zip(
        source.base.apertures, source.base.blocks,
        source.base.fallback_amplitudes, source.base.anchors, source.poses)
    for index, (aperture, block, amplitude, anchor, pose) in enumerate(
            components):
        geometry = _TrackGeometry(pose, times, world, sample_rate)
        leaves = _batch_leaves(
            aperture, source.base.frequencies, block, geometry)
        if leaves is None:
            return None
        plans.append((index, aperture, block, amplitude, anchor, positions,
                      sample_rate, pose, geometry, leaves))
    return plans


def _batch_leaves(aperture, frequencies, block, geometry):
    if aperture is None:
        return ()
    surfaces = _batch_surfaces(aperture, frequencies, block)
    if surfaces is None:
        return None
    ratio = geometry.bracket_bound[0]
    if not np.isfinite(ratio) or ratio < 0.0:
        return None
    return surfaces


def _batch_surfaces(aperture, frequencies, block):
    from ..physics.radiation_track_effective import _leaf_slices
    from .friction_gain_apertures import has_frame_aperture

    effective = np.asarray(block, dtype=complex).T
    leaves = _leaf_slices(
        aperture, frequencies, np.arange(effective.shape[1]))
    if leaves is None:
        return None
    if has_frame_aperture(aperture):
        return None
    return _leaf_surfaces(leaves, frequencies, effective)


def _leaf_surfaces(leaves, frequencies, effective):
    from ..physics.radiation_track import _surfaces

    surfaces = []
    for leaf, columns in leaves:
        surface = _batch_surface(leaf, columns, frequencies, effective)
        if surface is None:
            return None
        surfaces.append(surface)
    return tuple(surfaces)


def _batch_surface(leaf, columns, frequencies, effective):
    from ..physics.radiation_track import _surfaces

    local = _surfaces(leaf, frequencies)
    if local is None or len(local) != 1:
        return None
    return local[0], effective[:, columns]


def _batch_component_tasks(source, plans, receiver_at, out):
    from ..physics.posed_radiation import _track_fallback

    tasks = []
    for (index, aperture, block, amplitude, anchor, positions, sample_rate,
         pose, geometry, leaves) in plans:
        if aperture is None:
            out += _track_fallback(
                source.base, block, amplitude, anchor, positions,
                sample_rate, pose)
            continue
        tasks.extend(_batch_tasks(
            source, index, leaves, source.base.frequencies, geometry,
            receiver_at, sample_rate, out))
    return tasks


def _batch_tasks(source, component, leaves, frequencies, geometry, receiver_at,
                 sample_rate, out):
    for surface, modes in leaves:
        projected = modes @ surface.modes
        projected *= (surface.prefactor * frequencies)[:, None]
        yield dict(
            frequencies=frequencies, weights=surface.weights, modes=projected,
            points=surface.points, times=geometry.times,
            receiver_at=receiver_at, track_geometry=geometry,
            sample_rate=sample_rate, mode_kind="frequency", output=out,
            name=f"source:{id(source)}/component:{component}")


def local_gains(bank, start, stop, offset, margin: int = 0):
    """Output gains with at most Dmax/c earlier retarded pose history."""
    if not len(bank.frequency_hz):
        return np.zeros(0), np.zeros(0), 0
    listener = active_listener.get()
    window = window_for_span(bank, start, stop, margin, offset, listener)
    if listener is None:
        real = np.ascontiguousarray(bank.radiation_gain.real)
        return real, np.ascontiguousarray(bank.radiation_gain.imag), 0
    if fixed_listener_source(bank):
        gains = listener_gain(bank)
        return (np.ascontiguousarray(gains.real),
                np.ascontiguousarray(gains.imag), 0)
    gains = listener_gain_track(
        window.bank, window.geometry_count,
        context=window.listener_context())
    real, imag = window.trim_gains(gains.real, gains.imag)
    return real, imag, window.count


def fixed_listener_source(bank) -> bool:
    listener = active_listener.get()
    source = bank.radiation_source
    tracks = getattr(source, "poses", None)
    return (listener is not None and listener._static_positions
            and tracks is not None and constant_source(source))


def static_listener(listener) -> bool:
    positions = listener.positions
    return len(positions) <= 1 or np.allclose(positions, positions[0])


def expanded_bank(bank, n: int, offset: int = 0):
    source = bank.radiation_source
    if not hasattr(source, "poses"):
        return bank
    poses = _window_poses(source.poses, 0, n, offset)
    return replace(bank, radiation_source=_window_source(source, poses))


def full_gains(bank, n: int, offset: int = 0):
    if fixed_listener_source(bank):
        return fixed_gains(bank, n, (0, n))
    local = expanded_bank(bank, n, offset)
    gains = listener_gain_track(local, n)
    return (np.ascontiguousarray(gains.real),
            np.ascontiguousarray(gains.imag), n)


def window_gains(bank, n: int, span, offset: int):
    listener = active_listener.get()
    if not static_listener(listener) or not hasattr(
            bank.radiation_source, "poses"):
        return full_gains(bank, n, offset)
    if fixed_listener_source(bank):
        return fixed_gains(bank, n, span)
    start, stop = span
    first, last = start - offset, stop - offset
    poses = tuple(track[first:last]
                  for track in bank.radiation_source.poses)
    source = replace(bank.radiation_source, poses=poses)
    local = replace(bank, radiation_source=source)
    gains = listener_gain_track(
        local, stop - start, listener.positions[start:stop])
    full = np.zeros((len(bank.frequency_hz), n), dtype=complex)
    full[:, start:stop] = gains
    return (np.ascontiguousarray(full.real),
            np.ascontiguousarray(full.imag), n)


def fixed_gains(bank, n: int, span):
    gains = listener_gain(bank)
    full = np.zeros((len(bank.frequency_hz), n), dtype=complex)
    start, stop = span
    full[:, start:stop] = gains[:, None]
    return (np.ascontiguousarray(full.real),
            np.ascontiguousarray(full.imag), n)
