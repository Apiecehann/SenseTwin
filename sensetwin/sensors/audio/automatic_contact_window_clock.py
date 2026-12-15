"""Translate automatic-contact records between clip and window clocks."""
from __future__ import annotations

from dataclasses import replace

from .pbr_engine.core.contact_record import LoadInterval


def window_offset(observed):
    return observed.pre_roll_start_sample / observed.sample_rate


def shift_event(event, delta):
    contact = event.contact
    if contact is not None:
        contact = replace(contact, time_s=contact.time_s + delta)
    return replace(event, time_s=event.time_s + delta, contact=contact)


def shift_events(events, delta):
    return tuple(shift_event(event, delta) for event in events)


def shift_holds(holds, delta):
    return tuple(replace(hold, time_s=hold.time_s + delta)
                 for hold in holds)


def shift_supports(supports, delta):
    return tuple(replace(support, time_s=support.time_s + delta)
                 for support in supports)


def shift_preloads(preloads, delta):
    return tuple(replace(
        item, window_start_s=item.window_start_s + delta,
        window_end_s=item.window_end_s + delta) for item in preloads)


def local_holds(holds, duration, offset=0.0):
    rows = (clip_hold(hold, duration, offset) for hold in holds)
    return tuple(hold for hold in rows if hold is not None)


def local_supports(supports, duration, offset=0.0):
    rows = (clip_support(support, duration, offset) for support in supports)
    return tuple(support for support in rows if support is not None)


def clip_hold(hold, duration, offset=0.0):
    spans = _clipped_spans(hold, duration, offset)
    if not spans:
        return None
    return replace(hold, time_s=0.0, intervals=tuple(spans))


def clip_support(support, duration, offset=0.0):
    spans = _clipped_spans(support, duration, offset)
    if not spans:
        return None
    return replace(support, time_s=0.0, intervals=tuple(spans))


def _clipped_spans(record, duration, offset):
    rows = []
    for span in record.intervals:
        start = max(offset, record.time_s + span.start_s) - offset
        stop = min(offset + duration,
                   record.time_s + span.start_s + span.duration_s) - offset
        if stop > start:
            rows.append(LoadInterval(
                start, stop - start, span.force_n, span.compliance_m_n))
    return rows


def sample_times(batches):
    if not batches:
        return 0.0, 0.0
    return (batches[0].time_s - batches[0].duration_s,
            batches[-1].time_s)
