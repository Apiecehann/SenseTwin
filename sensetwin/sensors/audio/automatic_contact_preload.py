"""Atomic, control-interval integrated automatic preload windows."""
from __future__ import annotations

from dataclasses import replace
import math

from .automatic_contact_geometry import dot, scale
from .automatic_contact_model import AutomaticPreloadWindow
from .pbr_engine.core.contact_force import (
    MeasuredContactPreload, MeasuredSupportPreload,
)


class IncompletePreloadError(ValueError):
    """An event lacks complete, coherent active-contact evidence."""


def preload_window(evidence, active_keys, event_time_s, policy,
                   positions=None):
    """Integrate one common complete window or reject the whole event."""
    eligible = [index for index, item in enumerate(evidence)
                if item.batch.time_s <= event_time_s + 1.0e-9]
    if not eligible:
        raise IncompletePreloadError("event has no preceding capture")
    last = eligible[-1]
    selected = _select(evidence, last, policy.preload_window_s)
    _coverage(evidence, selected, active_keys)
    start = _start(evidence[selected[0]])
    end = evidence[last].batch.time_s
    duration = sum(evidence[index].batch.duration_s for index in selected)
    _duration(duration, policy.preload_window_s, start, end)
    preloads, supports = _window_loads(
        active_keys, evidence, selected, start, end)
    preloads, supports = _event_positions(preloads, supports, positions)
    return AutomaticPreloadWindow(
        evidence[last].batch.capture_sequence, event_time_s, start, end,
        tuple(preloads), tuple(supports))


def _event_positions(preloads, supports, positions):
    if positions is None:
        return preloads, supports
    moved = [replace(load, position_m=positions[load.pair])
             for load in preloads]
    support = [replace(load, position_m=positions[(load.port,)])
               for load in supports]
    return moved, support


def _window_loads(active_keys, evidence, selected, start, end):
    preloads, supports = [], []
    for key in sorted(active_keys):
        load = _integrate(key, evidence, selected, start, end)
        target = preloads if key[0] == "hold" else supports
        target.append(load)
    return preloads, supports


def _select(evidence, last, window):
    selected = [last]
    elapsed = evidence[last].batch.duration_s
    while elapsed < window - 1.0e-12:
        index = selected[-1] - 1
        if index < 0:
            raise IncompletePreloadError(
                "preload window exceeds capture history")
        elapsed += evidence[index].batch.duration_s
        selected.append(index)
    return tuple(reversed(selected))


def _coverage(evidence, selected, active_keys):
    wanted = set(active_keys)
    for position, index in enumerate(selected):
        item = evidence[index]
        actual = {contact.key for contact in item.contacts}
        _capture_coverage(item, actual, wanted)
        consecutive = _consecutive(evidence[index - 1].batch, item.batch)
        if position and not consecutive:
            raise IncompletePreloadError(
                "preload window crosses a capture gap")


def _capture_coverage(item, actual, wanted):
    if not item.complete or not wanted <= actual:
        raise IncompletePreloadError("active-contact coverage is incomplete")


def _consecutive(before, after):
    return (after.sample_index == before.sample_index + 1
            and after.capture_sequence > before.capture_sequence
            and math.isclose(after.time_s, before.time_s + after.duration_s,
                             rel_tol=1e-9, abs_tol=1e-12))


def _start(item):
    return item.batch.time_s - item.batch.duration_s


def _duration(duration, wanted, start, end):
    if start < -1.0e-12:
        raise IncompletePreloadError("preload window starts before capture")
    if duration < wanted - 1.0e-12:
        raise IncompletePreloadError(
            "capture durations do not cover the window")
    _close(end - start, duration, "preload window has a capture time gap")


def _close(actual, wanted, message):
    if not math.isclose(actual, wanted, rel_tol=1.0e-9, abs_tol=1.0e-12):
        raise IncompletePreloadError(message)


def _integrate(key, evidence, selected, start, end):
    contacts = [_contact_at(evidence[index], key) for index in selected]
    normal = contacts[0].normal
    if any(dot(normal, contact.normal) < 1.0 - 1.0e-6 for contact in contacts):
        raise IncompletePreloadError(
            "contact normal changes inside the window")
    impulse, torque = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    for index, contact in zip(selected, contacts):
        dt = evidence[index].batch.duration_s
        force, moment = _interval_wrench(contact, dt)
        impulse = tuple(a + b for a, b in zip(impulse, force))
        torque = tuple(a + b for a, b in zip(torque, moment))
    return _record(key, contacts[0], normal, impulse, torque, start, end)


def _interval_wrench(contact, dt):
    if contact.normal_impulse_ns is None:
        return scale(contact.force, dt), scale(contact.torque, dt)
    impulse = scale(contact.normal, contact.normal_impulse_ns)
    return impulse, scale(contact.torque, dt)


def _contact_at(evidence, key):
    return {contact.key: contact for contact in evidence.contacts}[key]


def _record(key, contact, normal, impulse, torque, start, end):
    common = (contact.position, normal, impulse, torque, end - start,
              start, end, contact.source)
    if key[0] == "hold":
        return MeasuredContactPreload(key[1], key[2], *common)
    return MeasuredSupportPreload(key[1], *common)
