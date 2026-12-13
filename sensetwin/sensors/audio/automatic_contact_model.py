"""Public records for the offline automatic-contact producer."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

from .pbr_engine.core.contact_force import (
    MeasuredContactPreload, MeasuredSupportPreload,
)
from .newton_contact import GroupFrame

Point = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]

@dataclass(frozen=True)
class FrameTransform:
    """Map Newton body coordinates to acoustic member-local coordinates."""

    position_m: Point = (0.0, 0.0, 0.0)
    quaternion_world_xyzw: Quaternion = (0.0, 0.0, 0.0, 1.0)
    def __post_init__(self) -> None:
        point(self.position_m, "transform position")
        quaternion(self.quaternion_world_xyzw)

@dataclass(frozen=True)
class AutomaticContactPolicy:
    """Entry, release and evidence-window thresholds for one capture run."""

    establish_force_n: float = 1.0
    release_force_n: float = 0.1
    establish_speed_m_s: float = 0.05
    min_duration_s: float = 0.02
    release_duration_s: float = 0.02
    capture_radius_m: float = 0.01
    preload_window_s: float = 0.02
    group_frame: GroupFrame | None = None
    impact_closing_speed_m_s: float = 0.05
    impact_normal_impulse_ns: float = 0.01
    macro_separation_s: float = 0.02
    friction_slip_epsilon_m_s: float = 0.0
    graph_rotation_drift_deg: float = 15.0
    graph_normal_drift_deg: float = 10.0
    graph_position_drift_m: float | None = None
    def __post_init__(self) -> None:
        for name in ("establish_force_n", "establish_speed_m_s",
                     "min_duration_s", "release_duration_s",
                     "capture_radius_m", "preload_window_s",
                     "impact_closing_speed_m_s",
                     "impact_normal_impulse_ns", "macro_separation_s",
                     "graph_rotation_drift_deg", "graph_normal_drift_deg"):
            positive(getattr(self, name), name)
        _position_drift(self.graph_position_drift_m)
        nonnegative(self.release_force_n, "release_force_n")
        nonnegative(self.friction_slip_epsilon_m_s,
                    "friction_slip_epsilon_m_s")
        if self.release_force_n > self.establish_force_n:
            raise ValueError("release_force_n exceeds establish_force_n")

def _position_drift(value):
    if value is not None:
        positive(value, "graph_position_drift_m")
@dataclass(frozen=True)
class PairAcousticSummary:
    """Measured substep evidence for one canonical unordered shape pair."""
    world: int
    shape0: int
    shape1: int
    substep_count: int
    occupied_substeps: int
    first_occupied_substep: int
    last_occupied_substep: int
    longest_absent_substeps: int
    normal_impulse_ns: float
    tangential_impulse_ns: Point
    friction_work_j: float
    slip_distance_m: float
    first_closing_speed_m_s: float
    first_midpoint_world_m: Point
    first_normal_a_to_b: Point
    occupancy_packed_bits: int | None = None
    first_contact_normal_impulse_ns: float | None = None
    compatibility_markers: tuple[str, ...] = field(
        default_factory=tuple, init=False)
    def __post_init__(self) -> None:
        _summary_identity(self)
        _summary_clock(self)
        _summary_measures(self)
        _summary_exact(self)
def _summary_exact(summary):
    if summary.occupancy_packed_bits is not None:
        _packed_occupancy(summary)
    if summary.first_contact_normal_impulse_ns is not None:
        _representative_impulse(summary)
    missing = (
        ("occupancy_mask_missing", summary.occupancy_packed_bits is None),
        ("first_contact_impulse_missing",
         summary.first_contact_normal_impulse_ns is None))
    object.__setattr__(summary, "compatibility_markers", tuple(
        name for name, absent in missing if absent))
def _packed_occupancy(summary):
    _packed_bits_value(summary)
    occupied = [index for index in range(summary.substep_count)
                if summary.occupancy_packed_bits & (1 << index)]
    _packed_counts(summary, occupied)
def _packed_bits_value(summary):
    bits = summary.occupancy_packed_bits
    _integer(bits, "packed occupancy")
    if bits < 0:
        raise ValueError("summary packed occupancy must be nonnegative bits")
    if bits.bit_length() > summary.substep_count:
        raise ValueError("summary packed occupancy exceeds substep count")
def _packed_counts(summary, occupied):
    if len(occupied) != summary.occupied_substeps:
        raise ValueError("summary packed occupancy count disagrees")
    if occupied and (occupied[0] != summary.first_occupied_substep
                     or occupied[-1] != summary.last_occupied_substep):
        raise ValueError("summary packed occupancy ordering disagrees")
def _representative_impulse(summary):
    impulse = summary.first_contact_normal_impulse_ns
    nonnegative(impulse, "summary first-contact impulse")
    if impulse > summary.normal_impulse_ns + 1.0e-6 * max(
            1.0, summary.normal_impulse_ns):
        raise ValueError("summary first-contact impulse exceeds total")
    if summary.occupied_substeps == 0 and impulse != 0.0:
        raise ValueError("empty summary has a representative impulse")
def _summary_identity(summary):
    _summary_integers(summary, ("world", "shape0", "shape1"))
    _summary_order(summary)
def _summary_integers(summary, names):
    for name in names:
        _integer(getattr(summary, name), name)
def _summary_order(summary):
    if summary.world < 0:
        raise ValueError("summary world must be nonnegative")
    if summary.shape0 >= summary.shape1:
        raise ValueError("summary shapes must be canonical and distinct")
def _summary_clock(summary):
    names = ("substep_count", "occupied_substeps",
             "first_occupied_substep", "last_occupied_substep",
             "longest_absent_substeps")
    _summary_integers(summary, names)
    count, occupied = summary.substep_count, summary.occupied_substeps
    if count <= 0 or not 0 <= occupied <= count:
        raise ValueError("summary substep occupancy is invalid")
    if occupied == 0:
        _empty_occupancy(summary)
        return
    _occupied_occupancy(summary)
    _absence_bound(summary)
def _empty_occupancy(summary):
    if (summary.first_occupied_substep != -1
            or summary.last_occupied_substep != -1
            or summary.longest_absent_substeps != summary.substep_count):
        raise ValueError("empty summary occupancy is invalid")
def _occupied_occupancy(summary):
    first, last = (summary.first_occupied_substep,
                   summary.last_occupied_substep)
    if not 0 <= first <= last < summary.substep_count:
        raise ValueError("summary occupied substep ordering is invalid")
    if last > first and summary.occupied_substeps < 2:
        raise ValueError("summary occupied substep count is invalid")
def _absence_bound(summary):
    first, last = (summary.first_occupied_substep,
                   summary.last_occupied_substep)
    leading, trailing = first, summary.substep_count - last - 1
    internal = last - first + 1 - summary.occupied_substeps
    minimum = max(leading, trailing, int(internal > 0))
    maximum = max(leading, trailing, internal)
    if not minimum <= summary.longest_absent_substeps <= maximum:
        raise ValueError("summary absence bound is invalid")
def _summary_measures(summary):
    for name in ("tangential_impulse_ns", "first_midpoint_world_m",
                 "first_normal_a_to_b"):
        point(getattr(summary, name), f"summary {name}")
    _unit_vector(summary.first_normal_a_to_b)
    for name in ("normal_impulse_ns", "friction_work_j", "slip_distance_m"):
        nonnegative(getattr(summary, name), f"summary {name}")
    _closing_speed(summary)
def _closing_speed(summary):
    if not math.isfinite(summary.first_closing_speed_m_s):
        raise ValueError("summary closing speed must be finite")
def _unit_vector(value):
    norm = math.sqrt(sum(item * item for item in value))
    if abs(norm - 1.0) > 1.0e-6:
        raise ValueError("summary normal must be unit length")
def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"summary {name} must be an integer")

@dataclass(frozen=True)
class AutomaticContactSpan:
    """One sustained member-member hold or one-ended external support."""
    kind: str
    port_a: str
    port_b: str
    start_s: float
    end_s: float
    normal: Point
    mean_force_n: float
    radius_m: float
    external_shape: int | None = None
    def __post_init__(self) -> None:
        _span_identity(self)
        point(self.normal, "span normal")
        nonnegative(self.start_s, "span start")
        nonnegative(self.end_s, "span end")
        if self.end_s <= self.start_s:
            raise ValueError("span end must follow start")
        nonnegative(self.mean_force_n, "mean force")
        positive(self.radius_m, "span radius")

@dataclass(frozen=True)
class AutomaticMemberPose:
    """A member's sampled pose in the optional group frame."""
    time_s: float
    member_id: str
    position_m: Point
    quaternion_xyzw: Quaternion
    def __post_init__(self) -> None:
        nonnegative(self.time_s, "pose time")
        identifier(self.member_id, "member_id")
        point(self.position_m, "pose position")
        quaternion(self.quaternion_xyzw)

@dataclass(frozen=True)
class AutomaticPreloadWindow:
    """Atomic measured evidence shared by all contacts at one event."""
    snapshot_id: int
    event_time_s: float
    start_s: float
    end_s: float
    preloads: tuple[MeasuredContactPreload, ...] = ()
    supports: tuple[MeasuredSupportPreload, ...] = ()

@dataclass(frozen=True)
class AutomaticContactDiagnostics:
    """Explicit outcomes that do not authorize an evidence fallback."""
    unresolved_shapes: tuple[Any, ...] = ()
    ambiguous_contacts: tuple[Any, ...] = ()
    ignored_contacts: tuple[Any, ...] = ()
    censored_start: bool = False
    censored_end: bool = False
    rejected_events: tuple[float, ...] = ()
    capture_gaps: tuple[Any, ...] = ()
    unsupported_contacts: tuple[Any, ...] = ()
    compatibility_markers: tuple[str, ...] = ()

@dataclass(frozen=True)
class AutomaticContactTimeline:
    """Pure automatic-contact output, independent of group construction."""
    spans: tuple[AutomaticContactSpan, ...] = ()
    preload_windows: tuple[AutomaticPreloadWindow, ...] = ()
    member_poses: tuple[AutomaticMemberPose, ...] = ()
    diagnostics: AutomaticContactDiagnostics = field(
        default_factory=AutomaticContactDiagnostics)
def _span_identity(span):
    if span.kind not in ("hold", "support"):
        raise ValueError("automatic span kind must be hold or support")
    identifier(span.port_a, "port_a")
    _span_second_port(span)
def _span_second_port(span):
    if span.kind == "hold":
        identifier(span.port_b, "port_b")
    elif span.port_b != "":
        raise ValueError("support spans have no port_b")


def point(value, name: str) -> Point:
    return _finite_vector(value, name, 3)


def quaternion(value) -> Point:
    result = _finite_vector(value, "quaternion", 4)
    if abs(math.sqrt(sum(item * item for item in result)) - 1) > 1.0e-6:
        raise ValueError("quaternion must be unit length")
    return result
def _finite_vector(value, name, length):
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} needs {length} finite numbers") from error
    if (len(result) != length
            or not all(math.isfinite(item) for item in result)):
        raise ValueError(f"{name} needs {length} finite numbers")
    return result

def identifier(value, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def positive(value, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def nonnegative(value, name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
