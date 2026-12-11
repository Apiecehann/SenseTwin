"""Control-interval member velocities and contact normal speeds."""
from __future__ import annotations

from dataclasses import replace

from .automatic_contact_geometry import dot, scale, sub


def member_velocities(current, previous, dt):
    """Finite-difference member origins over consecutive control steps."""
    if not previous or dt <= 0:
        return {}
    return {member: scale(sub(position, previous[member]), 1.0 / dt)
            for member, position in current.items() if member in previous}


def contact_speeds(found, previous, dt):
    """Measure relative normal velocity at each mapped contact port."""
    before = {contact.key: contact for contact in previous.contacts} if (
        previous) else {}
    return tuple(replace(contact, speed_m_s=_normal_speed(
        contact, before.get(contact.key), dt))
        for _, contact in sorted(found.items()))


def _normal_speed(contact, previous, dt):
    if previous is None or dt <= 0:
        return 0.0
    delta = sub(contact.port_a.position, previous.port_a.position)
    first = scale(delta, 1 / dt)
    second = first
    if contact.port_b is not None:
        delta = sub(contact.port_b.position, previous.port_b.position)
        second = scale(delta, 1 / dt)
    return abs(dot(sub(second, first), contact.normal))
