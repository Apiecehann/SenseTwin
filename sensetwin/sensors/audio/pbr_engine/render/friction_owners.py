"""Resolve prepared source segments into one drive per physical bank."""

from dataclasses import replace
import hashlib
from typing import NamedTuple

import numpy as np

from .friction_source_plan import FrictionRenderError


class JointPlan(NamedTuple):
    """A shared bank advanced through the entire observed interval."""

    bank: object
    drive: np.ndarray
    start: int
    key: tuple


def source_world(obs, source):
    event = getattr(obs, "contact_points", None)
    if event is not None:
        return event.world
    rows = [row for binding in getattr(obs, "point_bindings", ())
            for row in binding.rows]
    targets = {row.world for row in rows
               if (row.source_id, row.segment_id) ==
               (source.source_id, source.segment_id)}
    worlds = targets or _observed_worlds(obs, rows)
    if len(worlds) > 1:
        raise FrictionRenderError("ambiguous friction world")
    return next(iter(worlds), getattr(source, "world", 0))


def _observed_worlds(obs, rows):
    worlds = {row.world for row in rows}
    for binding in getattr(obs, "point_bindings", ()):
        for step in getattr(binding, "clock", ()):
            worlds.update(point.world for point in step.points)
    return worlds


def _bank_key(item, world=0):
    group = getattr(item, "group", None)
    if group is None:
        return None
    return physical_key(group, item.members, getattr(item, "world", world),
                        item.bank)


def physical_key(group, members, world, bank):
    names = tuple(sorted(members))
    if len(set(names)) != len(names):
        raise FrictionRenderError("duplicate bank member")
    # Keep the group/member prefix sortable with impact session keys.
    return group, names, world, _mechanical_signature(bank)


def _mechanical_signature(bank):
    source = getattr(bank, "radiation_source", None)
    base = getattr(source, "base", source)
    keys = getattr(base, "component_keys", ())
    labels = getattr(bank, "labels", ())
    digest = hashlib.sha256(repr((labels, keys)).encode())
    for values in (bank.frequency_hz, bank.rt60_s, bank.mass_kg,
                   *getattr(base, "blocks", ())):
        values = np.ascontiguousarray(values, "<f8")
        digest.update(repr(values.shape).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def bank_plans(prepared):
    """Group before chunking, materialize only the current native batch."""
    owners, anonymous = {}, []
    for source in prepared.sources:
        _register_source(source, owners, anonymous)
    impacts = _impact_drives(prepared)
    yield from anonymous
    for owner in sorted(owners):
        key, items = owners[owner]
        yield _with_impacts(_plan(key, items), impacts.get(key))


def _impact_drives(prepared):
    groups = {}
    for item in getattr(prepared, "impacts", ()):
        for part in getattr(item, "joint_drives", ()):
            groups.setdefault(part.key, []).append((part.start, part.drive))
    return groups


def _with_impacts(plan, impacts):
    if not impacts:
        return plan
    from .modal_energy_objects import _segment_drive
    from .windows import bank_window

    bank, drive, offset, key = plan
    parts = [(offset, drive), *impacts]
    first = min(start for start, _ in parts)
    if first < offset:
        stop = offset + len(bank.radiation_source.poses[0])
        bank = bank_window(bank, first, stop, offset)
    return JointPlan(bank, _segment_drive(bank, parts), first, key)


def _register_source(source, owners, anonymous):
    world = getattr(source, "world", 0)
    for item in source.banks:
        key = _bank_key(item, world)
        if key is None:
            anonymous.append((item.bank, item.drive, item.start, None))
            continue
        _register(item, key, owners)


def _register(item, key, owners):
    previous, items = owners.setdefault(key[:-1], (key, []))
    if previous != key:
        raise FrictionRenderError("incompatible physical bank basis")
    if items:
        _check_readout(items[0].bank, item.bank)
    items.append(item)


def _check_readout(first, second):
    for name in ("radiation_gain", "radiation_resistance"):
        _equal(getattr(first, name), getattr(second, name), name)
    if type(first.radiation_source) is not type(second.radiation_source):
        raise FrictionRenderError("conflicting bank radiation")
    _check_components(first.radiation_source, second.radiation_source)


def _equal(first, second, name):
    if not np.array_equal(first, second):
        raise FrictionRenderError(f"conflicting bank {name}")


def _check_components(first, second):
    if not hasattr(first, "base"):
        return
    a, b = first.base, second.base
    _equal(a.scale, b.scale, "scale")
    _components(a.fallback_amplitudes, b.fallback_amplitudes, "amplitudes")
    _components(a.anchors, b.anchors, "anchors")


def _components(a, b, name):
    for left, right in zip(a, b, strict=True):
        _equal(left, right, name)


def _order(item):
    data = np.ascontiguousarray(item.drive, "<f8")
    return item.start, hashlib.sha256(data).digest()


def _plan(key, items):
    if len(items) == 1:
        item = items[0]
        return item.bank, item.drive, item.start, key
    from .modal_energy_objects import _segment_drive

    items.sort(key=_order)
    first = items[0]
    bank = _posed_bank(first, items)
    segments = [(item.start, item.drive) for item in items]
    return bank, _segment_drive(bank, segments), first.start, key


def _posed_bank(first, items):
    source = first.bank.radiation_source
    if not hasattr(source, "poses"):
        return first.bank
    starts = [item.start - first.start for item in items]
    poses = [item.bank.radiation_source.poses for item in items]
    tracks = tuple(_join(starts, group) for group in zip(*poses, strict=True))
    return replace(first.bank, radiation_source=replace(source, poses=tracks))


def _join(starts, tracks):
    """Hold the last pose through gaps, as for single-bank decay."""
    count = max(i + len(track) for i, track in zip(starts, tracks))
    result = np.empty((count, 7))
    used = 0
    for start, track in zip(starts, tracks):
        end = start + len(track)
        shared = result[start:min(used, end)]
        _equal(shared, track[:len(shared)], "poses")
        if start > used:
            result[used:start] = result[used - 1]
        result[start:end] = track
        used = max(used, end)
    return result
