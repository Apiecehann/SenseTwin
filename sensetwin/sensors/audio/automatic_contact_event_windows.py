"""Dispatch automatic-contact events into atomic measured preload windows."""
from __future__ import annotations
from .automatic_contact_poses import event_port_positions
from .automatic_contact_preload import IncompletePreloadError, preload_window

def event_windows(evidence, active_history, gaps, event_times, policy,
                  captures, registry, ports, port_context=None):
    windows, rejected = [], []
    events = tuple(sorted(set(event_times)))
    cursor = 0
    for count in range(len(evidence) + 1):
        while _event_due(events, cursor, count, evidence):
            _dispatch_event(
                events[cursor], count, evidence, active_history, gaps,
                policy, windows, rejected, captures, registry, ports,
                port_context)
            cursor += 1
    return tuple(windows), tuple(rejected)
def _dispatch_event(event, count, evidence, active_history, gaps, policy,
                    windows, rejected, captures, registry, ports,
                    port_context):
    active = _active_at(active_history, count)
    following = _active_at(active_history, count + 1)
    if _active_changed(active, following):
        rejected.append(event)
        return
    _event(evidence[:count], active, gaps, event, policy, windows, rejected,
           captures, registry, ports, port_context)
def _active_at(active_history, count):
    if count <= 0 or not active_history:
        return ()
    return active_history[min(count - 1, len(active_history) - 1)]
def _active_changed(active, following):
    return bool(active) and following != active
def _event_due(events, cursor, count, evidence):
    if cursor >= len(events):
        return False
    if count == len(evidence):
        return True
    return events[cursor] < evidence[count].batch.time_s - 1e-12
def _event(evidence, active, gaps, event, policy, windows, rejected,
           captures, registry, ports, port_context):
    if _in_gap(event, gaps):
        rejected.append(event)
        return
    if not active:
        return
    positions = _load_positions(event_port_positions(
        captures, registry, ports, policy, event, port_context), active)
    _try_window(evidence, active, event, policy, positions, windows, rejected)
def _try_window(evidence, active, event, policy, positions, windows, rejected):
    try:
        windows.append(preload_window(evidence, active, event, policy,
                                      positions))
    except IncompletePreloadError:
        rejected.append(event)
def _load_positions(positions, active):
    result = {}
    for key in active:
        result[key] = positions[_load_port(key)]
        result[_load_key(key)] = result[key]
    return result
def _load_port(key):
    return key[2] if key[0] == "hold" else key[1]
def _load_key(key):
    return (key[1], key[2]) if key[0] == "hold" else (key[1],)
def _in_gap(event, gaps):
    return any(start - 1e-12 <= event < end - 1e-12 for start, end in gaps)
