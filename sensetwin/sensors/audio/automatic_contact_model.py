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

    def __post_init__(self) -> None:
        for name in ("establish_force_n", "establish_speed_m_s",
                     "min_duration_s", "release_duration_s",
                     "capture_radius_m", "preload_window_s"):
            positive(getattr(self, name), name)
        nonnegative(self.release_force_n, "release_force_n")
        if self.release_force_n > self.establish_force_n:
            raise ValueError("release_force_n exceeds establish_force_n")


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
    if len(result) != length or not all(math.isfinite(item) for item in result):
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
