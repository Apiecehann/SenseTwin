"""Pure motion gates and impulse/momentum confirmation for impacts."""
from .automatic_contact_geometry import dot, sub, unit

MIN_DELTA_V = 1.0e-3
MIN_DELTA_OMEGA = 1.0e-2
MIN_IMPULSE_NS = 1.0e-5
MAX_RESIDUAL = 1.0


def batch_motion(batch):
    from .automatic_contact_motion import MemberMotion, MotionRecord
    values = getattr(batch, "member_motion", None)
    if values is None:
        raise ValueError("v5 impact detection requires member_motion")
    if isinstance(values, MotionRecord):
        return values
    members = tuple(MemberMotion(**item) for item in values["members"])
    return MotionRecord(values["time_s"], values["source"], members)


def known_motion(motion):
    return motion is not None and all(
        item.source != "unknown" for item in motion.members)


class MotionView:
    """One capture's member-motion map and fixed object passivity index."""

    def __init__(self, motion, passive):
        self.motion = motion
        self.by_member = {item.member_id: item for item in motion.members}
        self.passive = passive


def passive_members(objects):
    return frozenset(item.id for item in objects if _passive(item))


def pair_motion(row, view):
    if view is None:
        return False
    members = tuple(view.by_member.get(name) for name in (
        row.member_a, row.member_b))
    if any(item is None or item.source == "unknown" for item in members):
        return False
    passive = [item for item, name in zip(members, (
        row.member_a, row.member_b)) if name in view.passive]
    return any(changed(item) for item in passive)


def sustained_normal_motion(row, view, candidate):
    """Accept measured passive motion directed into the contact normal."""
    if view is None:
        return False
    normal = unit(candidate.normal_world)
    return any(_normal_speed(view.by_member.get(name), normal) >= MIN_DELTA_V
               for name in (row.member_a, row.member_b)
               if name in view.passive)


def _normal_speed(motion, normal):
    if motion is None or motion.source == "unknown":
        return 0.0
    return max(abs(dot(motion.start_v_m_s, normal)),
               abs(dot(motion.end_v_m_s, normal)))


def _passive(obj):
    if getattr(obj, "is_static", False):
        return False
    return not (getattr(obj, "actuated", False)
                or getattr(obj, "is_actuated", False))


def changed(motion):
    return (motion.max_delta_v_m_s >= MIN_DELTA_V
            or motion.max_delta_omega_rad_s >= MIN_DELTA_OMEGA)


def momentum_matches(candidate, row, view):
    normal = unit(row.normal_world)
    measured = normal_change(view.by_member[row.member_b], normal)
    measured -= normal_change(view.by_member[row.member_a], normal)
    scale = candidate.first_impulse_ns * inverse_mass(row)
    return abs(measured - scale) <= MAX_RESIDUAL * max(
        abs(scale), MIN_IMPULSE_NS)


def normal_change(motion, normal):
    return dot(sub(motion.end_v_m_s, motion.start_v_m_s), normal)


def inverse_mass(row):
    return ((0.0 if row.static_a else 1.0 / row.mass_a)
            + (0.0 if row.static_b else 1.0 / row.mass_b))


def has_contact(row):
    return row.normal_impulse_ns >= MIN_IMPULSE_NS


def telemetry(row, view):
    return {name: {
        "max_delta_v_m_s": view.by_member[name].max_delta_v_m_s,
        "max_delta_omega_rad_s": view.by_member[name].max_delta_omega_rad_s,
        "source": view.by_member[name].source,
    } for name in (row.member_a, row.member_b)}
