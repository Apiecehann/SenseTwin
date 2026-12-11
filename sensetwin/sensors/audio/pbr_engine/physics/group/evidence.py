"""Select causal automatic evidence for one event and its active spans."""
from __future__ import annotations

from .auto_statics import coherent_window
from .model import GroupObjectError

_TOLERANCE_S = 1.0e-12


def event_evidence(preloads, support_preloads, event_time_s, holds,
                   hold_spans, active_holds, supports, start_s, end_s, auto):
    """Select latest rows, then validate the active automatic evidence set."""
    if not auto:
        return _manual(preloads, support_preloads, event_time_s)
    measured = _latest(_preceding(preloads, event_time_s), _pair)
    external = _latest(_preceding(support_preloads, event_time_s),
                       lambda item: item.port)
    measured = _active_internal(measured, active_holds)
    external = _active_external(external, supports)
    _hold_windows(measured, holds, hold_spans, active_holds, start_s, end_s)
    _support_windows(external, supports, start_s, end_s)
    coherent_window(measured + external, event_time_s)
    return measured, external


def _manual(preloads, support_preloads, event_time_s):
    measured = _for_event(preloads, event_time_s)
    external = _latest_supports(support_preloads, event_time_s)
    return measured, external


def _latest(rows, key):
    found = {}
    for item in rows:
        identity = key(item)
        previous = found.get(identity)
        if previous is None or item.window_end_s > previous.window_end_s:
            found[identity] = item
    return tuple(found[name] for name in sorted(found))


def _preceding(rows, event_time_s):
    return tuple(item for item in rows
                 if item.window_end_s <= event_time_s + _TOLERANCE_S)


def _pair(item):
    return tuple(sorted(item.pair))


def _for_event(preloads, event_time_s):
    if not preloads:
        return ()
    latest = _latest(_preceding(preloads, event_time_s), _pair)
    if not latest:
        raise GroupObjectError("No measured pre-load precedes the event")
    return latest


def _latest_supports(preloads, event_time_s):
    if not preloads:
        return ()
    latest = _latest(_preceding(preloads, event_time_s), lambda item: item.port)
    if not latest:
        raise GroupObjectError("No support pre-load precedes the event")
    return latest


def _active_internal(preloads, holds):
    pairs = {tuple(sorted((hold.port_a, hold.port_b))) for hold in holds}
    return tuple(item for item in preloads if _pair(item) in pairs)


def _active_external(preloads, supports):
    ports = {item.port for item in supports}
    return tuple(item for item in preloads if item.port in ports)


def _hold_windows(preloads, holds, hold_spans, active_holds, start_s, end_s):
    active = {id(hold) for hold in active_holds}
    spans = _active_spans(holds, hold_spans, active, start_s, end_s)
    for item in preloads:
        span = spans.get(_pair(item))
        if span is None:
            raise GroupObjectError("Pre-load has no active hold interval")
        _inside(item, span, "hold")


def _active_spans(holds, hold_spans, active, start_s, end_s):
    found = {}
    for hold, rows in zip(holds, hold_spans):
        if id(hold) in active:
            _add_span(found, hold, rows, start_s, end_s)
    return found


def _add_span(found, hold, rows, start_s, end_s) -> None:
    span = _covering(rows, start_s, end_s)
    if span is not None:
        found[tuple(sorted((hold.port_a, hold.port_b)))] = span


def _support_windows(preloads, supports, start_s, end_s):
    by_port = {item.port: item for item in supports}
    for item in preloads:
        record = by_port[item.port]
        span = _support_span(record, start_s, end_s)
        _inside(item, span, "external support")


def _support_span(record, start_s, end_s):
    for row in record.intervals:
        span = (record.time_s + row.start_s,
                record.time_s + row.start_s + row.duration_s)
        if _covering((span,), start_s, end_s):
            return span
    raise GroupObjectError("Support pre-load has no active support interval")


def _covering(rows, start_s, end_s):
    return next((row for row in rows
                 if row[0] <= start_s + _TOLERANCE_S
                 and end_s <= row[1] + _TOLERANCE_S), None)


def _inside(item, span, role) -> None:
    start, end = span
    if (item.window_start_s < start - _TOLERANCE_S
            or item.window_end_s > end + _TOLERANCE_S):
        raise GroupObjectError(
            f"Automatic pre-load window lies outside its active {role}"
        )
