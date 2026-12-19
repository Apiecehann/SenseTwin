"""Stable linear merge of authored and measured automatic-contact events."""
from __future__ import annotations


def merge_events(authored, generated):
    """Measured unique matches replace authored rows without reordering."""
    left = tuple(sorted(authored, key=lambda event: event.time_s))
    right = tuple(sorted(generated, key=lambda event: event.time_s))
    return _merge_step(left, right, 0, 0, [])


def _merge_step(left, right, first, second, merged):
    while first < len(left) or second < len(right):
        if _take_authored(left, right, first, second):
            merged.append(left[first])
            first += 1
            continue
        first, second = _merge_group(left, right, first, second, merged)
    return tuple(merged)


def _merge_group(left, right, first, second, merged):
    stop = _group_stop(right, second)
    group = right[second:stop]
    matched = _unique_match(left, first, group)
    merged.extend(group if matched is None else (matched,))
    first += int(matched is not None)
    return first, stop


def _take_authored(left, right, first, second):
    if second >= len(right):
        return True
    return first < len(left) and left[first].time_s < right[second].time_s


def _group_stop(events, start):
    stop = start + 1
    while stop < len(events) and events[stop].time_s == events[start].time_s:
        stop += 1
    return stop


def _unique_match(authored, first, generated):
    if first >= len(authored) or len(generated) != 1:
        return None
    event, candidate = authored[first], generated[0]
    return _match_event(event, candidate)


def _match_event(event, candidate):
    if not _same_pair(event, candidate):
        return None
    if not _within_contact(event, candidate):
        return None
    return candidate


def _same_pair(event, candidate):
    left = event.contact
    right = candidate.contact
    if left is None or right is None:
        return False
    return tuple(sorted((left.port_a, left.port_b))) == tuple(
        sorted((right.port_a, right.port_b)))


def _within_contact(event, candidate):
    end = candidate.time_s + candidate.contact.duration_s + 1e-12
    return event.time_s <= end


def merge_automatic_contact_events(existing, generated, sustained,
                                   diagnostics=None):
    """Replace measured matches and suppress only unique sustained jitter."""
    diagnostics = {} if diagnostics is None else diagnostics
    outcomes = {"keep": [], "replace": [], "suppress": [], "ambiguous": []}
    for event in existing:
        outcomes[_event_action(event, generated, sustained)].append(event)
    diagnostics.update(
        replaced_events=outcomes["replace"],
        suppressed_events=outcomes["suppress"],
        ambiguous_events=outcomes["ambiguous"])
    return tuple(sorted((*outcomes["keep"], *outcomes["ambiguous"],
                         *generated), key=lambda event: event.time_s))

def _event_action(event, generated, sustained):
    action = _unique_action(_generated_matches(event, generated), "replace")
    if action != "keep":
        return action
    return _unique_action(_sustained_matches(event, sustained), "suppress")

def _unique_action(matches, unique):
    return (unique if len(matches) == 1 else
            "ambiguous" if len(matches) > 1 else "keep")

def _generated_matches(event, generated):
    pair = _event_pair(event)
    if pair is None:
        return ()
    return tuple(item for item in generated
                 if tuple(sorted((item.contact.port_a,
                                  item.contact.port_b))) == pair
                 and abs(item.time_s - event.time_s) <= (
                     item.contact.duration_s or 1.0e-9) + 1.0e-12)

def _sustained_matches(event, sustained):
    pair = _event_pair(event)
    if pair is None:
        return ()
    return tuple(item for item in sustained
                 if (item.port_a, item.port_b) == pair
                 and item.start_s - 1.0e-12 <= event.time_s
                 <= item.end_s + 1.0e-12)

def _event_pair(event):
    contact = event.contact
    if contact is None or not contact.port_a or not contact.port_b:
        return None
    return tuple(sorted((contact.port_a, contact.port_b)))


def _commit_record(record):
    from dataclasses import replace
    from .automatic_contact_window_clock import shift_event

    confirmed = record.payload.get("confirmed_s")
    if confirmed is None:
        return record
    payload = dict(record.payload, onset_s=record.time_s)
    if "event" in payload:
        delta = confirmed - record.time_s
        payload["event"] = shift_event(payload["event"], delta)
    return replace(record, time_s=confirmed, payload=payload)


class WindowEvents:
    def __init__(self):
        self.records = []

    def append(self, record):
        if record.payload["kind"] in ("impact", "push_onset"):
            self.records.append(_commit_record(record))
