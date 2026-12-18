"""Pure motion gates and impulse/momentum confirmation for impacts."""
from copy import copy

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
        raise ValueError("v6 impact detection requires member_motion")
    if isinstance(values, MotionRecord):
        return values
    members = tuple(MemberMotion(**item) for item in values["members"])
    return MotionRecord(values["time_s"], values["source"], members)


def known_motion(motion):
    return motion is not None and all(
        item.source != "unknown" for item in motion.members)


class MotionView:
    """One capture's motion map and explicit member role partition."""

    def __init__(self, motion, passive, capture_end_s=None, *, static=(),
                 actuated=()):
        self.motion = motion
        self.by_member = {item.member_id: item for item in motion.members}
        self.passive = frozenset(passive)
        self.static = frozenset(static)
        self.actuated = frozenset(actuated)
        self.capture_end_s = motion.time_s if capture_end_s is None else (
            capture_end_s)
        self.measured_impulse_ns = None

    def with_measured_impulse(self, value):
        view = copy(self)
        view.measured_impulse_ns = value
        return view


def member_roles(objects):
    """Partition scene members into explicit passive/static/actuated roles."""
    passive, static, actuated = set(), set(), set()
    for item in objects:
        role = _role(item)
        {"passive": passive, "static": static,
         "actuated": actuated}[role].add(item.id)
    return frozenset(passive), frozenset(static), frozenset(actuated)


def pair_motion(row, view):
    if view is None:
        return False
    members = pair_members(row, view)
    if any(item is None or item.source == "unknown" for item in members):
        return False
    return any(changed(item) for item, role in zip(
        members, pair_roles(row, view)) if role == "passive")


def _role(obj):
    if getattr(obj, "is_static", False):
        return "static"
    if getattr(obj, "actuated", False) or getattr(obj, "is_actuated", False):
        return "actuated"
    return "passive"


def changed(motion):
    return (motion.max_delta_v_m_s >= MIN_DELTA_V
            or motion.max_delta_omega_rad_s >= MIN_DELTA_OMEGA)


def momentum_matches(candidate, row, view, window_s):
    if not event_motion_window(candidate, view, window_s):
        return False
    measured = _measured_momentum(row, view)
    if measured is None:
        return False
    scale = expected_scale(candidate, row, view)
    return abs(measured - scale) <= residual_limit(row, view) * max(
        abs(scale), MIN_IMPULSE_NS) + 1.0e-12


def _measured_momentum(row, view):
    measured = getattr(view, "measured_impulse_ns", None)
    return measured_passive_momentum(row, view) if measured is None else (
        measured)


def measured_passive_momentum(row, view):
    members = passive_pair(row, view)
    if all(member is None for member in members):
        return None
    normal = unit(row.normal)
    measured = passive_normal_change(members, normal, row)
    if abs(measured) < MIN_IMPULSE_NS:
        return None
    return measured


def residual_limit(row, view):
    """Allow external hand work, but keep free-free momentum strict."""
    actuated = sorted(pair_roles(row, view)) == ["actuated", "passive"]
    return ACTUATED_RESIDUAL if actuated else MAX_RESIDUAL


def expected_scale(candidate, row, view):
    impulse = getattr(candidate, "momentum_impulse_ns", None)
    if impulse is None:
        impulse = candidate.rise_impulse_ns
    roles = sorted(pair_roles(row, view))
    if roles in (["actuated", "passive"], ["passive", "static"]):
        return impulse / passive_mass(row, view)
    return impulse * inverse_mass(row)


def passive_mass(row, view):
    names = (row.member_a, row.member_b)
    roles = pair_roles(row, view)
    index = roles.index("passive")
    return row.mass_a if names[index] == row.member_a else row.mass_b


def pair_roles(row, view):
    return (_member_role(row.member_a, row.static_a, view),
            _member_role(row.member_b, row.static_b, view))


def _member_role(name, static, view):
    if static or name in view.static:
        return "static"
    if name in view.actuated:
        return "actuated"
    return "passive"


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
    return tuple(view.by_member.get(name) if role == "passive" else None
                 for name, role in zip(
                     (row.member_a, row.member_b), pair_roles(row, view)))


def pair_members(row, view):
    return tuple(view.by_member.get(name)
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
