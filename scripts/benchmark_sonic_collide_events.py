"""Streaming motion/event and friction-energy telemetry audit."""
from __future__ import annotations

import math

ERROR_LIMIT = 32


def policy_thresholds(policy):
    """Read effective thresholds from serialized or reconstructed policy."""
    if isinstance(policy, dict):
        return policy.get("values", policy)
    return {name: getattr(policy, name) for name in (
        "impact_closing_speed_m_s", "impact_normal_impulse_ns",
        "impact_peak_force_n") if hasattr(policy, name)}


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _positive(value):
    return _finite(value) and value > 0.0


def _event_time_errors(event, duration, previous):
    time_s = event.get("time_s")
    if not _finite(time_s) or not 0.0 <= time_s <= duration:
        return ["event outside clip"], time_s
    return ([] if time_s >= previous else ["event order"]), time_s


def _event_port_errors(event, ports):
    endpoints = event.get("ports", [event.get("port_a"), event.get("port_b")])
    return ["event port" for port in endpoints if port not in ports]


def _impact_errors(event):
    speed = event.get("closing_speed_m_s")
    motion = event.get("motion_evidence", {})
    before = motion.get("pre_speed_m_s", motion.get("pre_speed"))
    after = motion.get("post_speed_m_s", motion.get("post_speed"))
    errors = _impact_speed_errors(speed)
    if not _motion_changed(before, after, motion):
        errors.append("impact motion evidence")
    if _push_classified_as_impact(event):
        errors.append("push classified as impact")
    return errors


def _impact_speed_errors(speed):
    if _positive(speed):
        return []
    return ["impact motion-first closing speed"]


def _impact_policy_errors(event, policy):
    if not policy:
        return []
    contact = event.get("contact") or {}
    speed = event.get("qualification_closing_speed_m_s")
    impulse = event.get("qualification_impulse_ns")
    force = event.get("qualification_peak_force_n")
    speed = event.get("closing_speed_m_s") if speed is None else speed
    impulse = contact.get("impulse_ns") if impulse is None else impulse
    force = contact.get("peak_force_n") if force is None else force
    checks = ((speed, policy.get("impact_closing_speed_m_s")),
              (impulse, policy.get("impact_normal_impulse_ns")),
              (force, policy.get("impact_peak_force_n")))
    return ["impact policy threshold" for value, limit in checks
            if limit is not None and (not _finite(value) or value < limit)]


def _push_classified_as_impact(event):
    return event.get("push_only") or not event.get("motion_first", False)


def _motion_changed(before, after, motion):
    if before is not None or after is not None:
        return _finite(before) and _finite(after) and after > before
    return _member_motion_changed(motion)


def _member_motion_changed(members):
    return bool(members) and all(
        _known_member(item) for item in members.values()) and any(
            _member_changed(item) for item in members.values())


def _known_member(item):
    source = item.get("source")
    return bool(source) and source != "unknown"


def _member_changed(item):
    delta_v = item.get("max_delta_v_m_s", 0.0)
    delta_w = item.get("max_delta_omega_rad_s", 0.0)
    return (_finite(delta_v) and delta_v >= 1.0e-3) or (
        _finite(delta_w) and delta_w >= 1.0e-2)


def _event_errors(event, duration, ports, previous, counts):
    event = _event_payload(event)
    kind = event.get("event_type", event.get("kind"))
    errors, time_s = _event_time_errors(event, duration, previous)
    if kind not in ("impact", "push_onset"):
        errors.append("event kind")
        return errors, time_s
    errors.extend(_event_port_errors(event, ports))
    if kind == "push_onset":
        counts["push_onset"] += 1
        _first_time(counts, "first_event_s", time_s)
        return errors, time_s
    errors.extend(_impact_errors(event))
    counts["impact"] += 1
    _first_time(counts, "first_event_s", time_s)
    _first_time(counts, "first_impact_s", time_s)
    _first_time(counts, "first_radiating_event_s", time_s)
    return errors, time_s


def _event_payload(record):
    payload = record.get("payload")
    if not isinstance(payload, dict):
        return record
    event = payload.get("event", {})
    contact = event.get("contact", {})
    motion = payload.get("telemetry", {})
    return {**event, "kind": payload.get("kind"),
            "time_s": record.get("time_s", event.get("time_s")),
            "ports": [contact.get("port_a", payload.get("port_a")),
                      contact.get("port_b", payload.get("port_b"))],
            "closing_speed_m_s": event.get("v_impact_m_s"),
            "contact": event.get("contact", {}),
            "motion_evidence": motion,
            "motion_first": payload.get("kind") == "impact" and bool(motion)}


def audit_events(records, duration_s, ports, policy=None):
    """Consume ordered event telemetry, retaining only scalar counters."""
    counts = {"impact": 0, "push_onset": 0, "motion_unknown": 0,
              "source_energy_j": 0.0, "errors": [], "error_count": 0,
              "first_event_s": None, "first_friction_s": None,
              "first_radiating_event_s": None, "first_impact_s": None}
    previous = -math.inf
    for record in records:
        if _is_event(record):
            previous = _audit_event(
                record, duration_s, ports, previous, counts, policy)
        else:
            _audit_other(record, counts)
    _finish_audit(counts)
    return counts


def _finish_audit(counts):
    starts = [counts[name] for name in ("first_event_s", "first_friction_s")
              if counts[name] is not None]
    if starts:
        counts["first_event_s"] = min(starts)
    if counts["first_impact_s"] is not None:
        counts["first_radiating_event_s"] = counts["first_impact_s"]
    counts.pop("first_impact_s")


def _is_event(record):
    return record.get("kind") in ("impact", "push_onset") or (
        record.get("kind") == "event"
        and record.get("name") != "automatic_contact.friction_chunk")


def _audit_event(record, duration, ports, previous, counts, policy=None):
    errors, time_s = _event_errors(record, duration, ports, previous, counts)
    _add_errors(counts, errors)
    _audit_policy(record, counts, policy)
    return max(previous, time_s if _finite(time_s) else previous)


def _first_time(counts, name, time_s):
    if _finite(time_s) and counts[name] is None:
        counts[name] = time_s


def _audit_other(record, counts):
    kind = record.get("kind")
    if kind == "motion" and not record.get("known", True):
        counts["motion_unknown"] += 1
    if kind == "friction" or record.get("name") == (
            "automatic_contact.friction_chunk"):
        _audit_friction(record, counts)


def _audit_policy(record, counts, policy):
    event = _event_payload(record)
    kind = event.get("event_type", event.get("kind"))
    if kind == "impact":
        _add_errors(counts, _impact_policy_errors(event, policy))


def _audit_friction(record, counts):
    payload = record.get("payload")
    rows = payload.get("rows", ()) if isinstance(payload, dict) else ()
    _record_friction_origin(rows, counts)
    energy = _friction_energy(record)
    if not _finite(energy) or energy < 0.0:
        _add_errors(counts, ["friction source energy"])
    else:
        counts["source_energy_j"] += energy


def _record_friction_origin(rows, counts):
    starts = [row.get("start_s") for row in rows
              if _finite(row.get("start_s"))]
    if starts:
        _first_time(counts, "first_friction_s", min(starts))
    radiating = _first_positive_start(rows)
    if counts["impact"] == 0:
        _first_time(counts, "first_radiating_event_s", radiating)


def _first_positive_start(rows):
    starts = [row.get("start_s") for row in rows
              if _positive(row.get("power_w"))
              and _finite(row.get("start_s"))]
    return min(starts) if starts else None


def _add_errors(counts, errors):
    counts["error_count"] += len(errors)
    remaining = max(0, ERROR_LIMIT - len(counts["errors"]))
    counts["errors"].extend(errors[:remaining])


def _friction_energy(record):
    payload = record.get("payload")
    if not isinstance(payload, dict):
        return record.get("energy_j", record.get("work_j", 0.0))
    return _rows_energy(payload.get("rows", ()))


def _rows_energy(rows):
    energy = 0.0
    for row in rows:
        power = row.get("power_w", 0.0)
        duration = row.get("end_s", 0.0) - row.get("start_s", 0.0)
        valid = _finite(power) and _finite(duration)
        if not valid or min(power, duration) < 0:
            return math.nan
        energy += power * duration
    return energy
