"""Pure motion gates and impulse/momentum confirmation for impacts."""
from .automatic_contact_geometry import dot, sub, unit

MIN_DELTA_V = 1.0e-3
MIN_DELTA_OMEGA = 1.0e-2
MIN_IMPULSE_NS = 1.0e-5
MAX_RESIDUAL = 0.5
ACTUATED_RESIDUAL = 1.0
MOMENTUM_TIME_TOLERANCE_S = 1.0e-9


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

    def __init__(self, motion, passive, capture_end_s=None):
        self.motion = motion
        self.by_member = {item.member_id: item for item in motion.members}
        self.passive = passive
        self.capture_end_s = motion.time_s if capture_end_s is None else (
            capture_end_s)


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


def momentum_matches(candidate, row, view, window_s):
    if not event_motion_window(candidate, view, window_s):
        return False
    measured = measured_passive_momentum(row, view)
    if measured is None:
        return False
    scale = candidate.rise_impulse_ns * inverse_mass(row)
    return abs(measured - scale) <= residual_limit(row, view) * max(
        abs(scale), MIN_IMPULSE_NS) + 1.0e-12


def measured_passive_momentum(row, view):
    members = passive_pair(row, view)
    if all(member is None for member in members):
        return None
    normal = unit(row.normal_world)
    measured = passive_normal_change(members, normal, row)
    if abs(measured) < MIN_IMPULSE_NS:
        return None
    return measured


def residual_limit(row, view):
    """Allow external hand work, but keep free-free momentum strict."""
    actuated = (not row.static_a and not row.static_b
                and any(member is None for member in passive_pair(
                    row, view)))
    return ACTUATED_RESIDUAL if actuated else MAX_RESIDUAL


def event_motion_window(candidate, view, window_s):
    """Use this capture, or the immediately preceding lookahead capture."""
    end = view.capture_end_s
    start = end - window_s
    first = candidate.first_contact_s
    return (start - MOMENTUM_TIME_TOLERANCE_S <= first
            <= end + MOMENTUM_TIME_TOLERANCE_S
            and candidate.rise_duration_s <= window_s
            + MOMENTUM_TIME_TOLERANCE_S)


def passive_pair(row, view):
    return tuple(view.by_member[name] if name in view.passive else None
                 for name in (row.member_a, row.member_b))


def passive_normal_change(members, normal, row):
    first, second = members
    return _normal_change(second, normal) - _normal_change(first, normal)


def _normal_change(motion, normal):
    return 0.0 if motion is None else normal_change(motion, normal)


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
