"""Public records for the offline automatic-contact producer."""
from __future__ import annotations

from dataclasses import dataclass, field

from .automatic_contact_model_validation import (
    impact_identity, impact_measures, identifier, nonnegative,
    packed_occupancy, point, positive, quaternion, span_identity,
    summary_clock, summary_identity, summary_measures,
)
from .newton_contact import GroupFrame
from .pbr_engine.core.contact_force import (
    MeasuredContactPreload, MeasuredSupportPreload,
)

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
    impact_peak_force_n: float = 10.0
    macro_separation_s: float = 0.02
    friction_slip_epsilon_m_s: float = 0.0
    graph_rotation_drift_deg: float = 15.0
    graph_normal_drift_deg: float = 10.0
    graph_position_drift_m: float | None = None
    derive_geometry_limits: bool = False

    def __post_init__(self) -> None:
        _geometry_flag(self.derive_geometry_limits)
        for name in ("establish_force_n", "establish_speed_m_s",
                     "min_duration_s", "release_duration_s",
                     "capture_radius_m", "preload_window_s",
                     "impact_closing_speed_m_s",
                      "impact_normal_impulse_ns", "macro_separation_s",
                      "impact_peak_force_n",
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


def _geometry_flag(value):
    if not isinstance(value, bool):
        raise ValueError("derive_geometry_limits must be a bool")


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
    occupancy_packed_bits: int
    rolling_work_j: float
    spin_work_j: float
    slip_speed_m_s: float
    rolling_speed_rad_s: float
    spin_speed_rad_s: float

    def __post_init__(self) -> None:
        summary_identity(self)
        summary_clock(self)
        summary_measures(self)
        packed_occupancy(self)


@dataclass(frozen=True)
class PairImpactRun:
    """One maximal positive-impulse run within occupied pair-substeps."""
    sample_index: int
    world: int
    shape0: int
    shape1: int
    first_positive_substep: int
    first_positive_normal_impulse_ns: float
    first_positive_closing_speed_m_s: float
    midpoint_world_m: Point
    normal_a_to_b: Point
    peak_substep_normal_impulse_ns: float
    peak_substep_index: int
    rise_normal_impulse_ns: float
    peak_normal_force_n: float
    first_positive_relative_normal_speed_m_s: float
    post_peak_relative_velocity_m_s: Point
    post_peak_relative_angular_velocity_rad_s: Point
    substep_time_s: float

    def __post_init__(self) -> None:
        impact_identity(self)
        impact_measures(self)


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
        span_identity(self)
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
    unresolved_shapes: tuple[object, ...] = ()
    ambiguous_contacts: tuple[object, ...] = ()
    ignored_contacts: tuple[object, ...] = ()
    censored_start: bool = False
    censored_end: bool = False
    rejected_events: tuple[float, ...] = ()
    capture_gaps: tuple[object, ...] = ()
    unsupported_contacts: tuple[object, ...] = ()


@dataclass(frozen=True)
class AutomaticContactTimeline:
    """Pure automatic-contact output, independent of group construction."""
    spans: tuple[AutomaticContactSpan, ...] = ()
    preload_windows: tuple[AutomaticPreloadWindow, ...] = ()
    member_poses: tuple[AutomaticMemberPose, ...] = ()
    diagnostics: AutomaticContactDiagnostics = field(
        default_factory=AutomaticContactDiagnostics)
