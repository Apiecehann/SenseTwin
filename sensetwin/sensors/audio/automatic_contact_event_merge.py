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
