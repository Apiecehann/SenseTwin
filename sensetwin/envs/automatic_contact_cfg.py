"""Label-based automatic-contact capture configuration."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from sensetwin.sim.backends import configclass


def recorder_options(cfg, *, work=False, capacity=262144):
    """Request fault isolation only for automatic audio substeps."""
    capture = getattr(cfg, "capture_substeps", False)
    options = dict(
        summary_capacity=getattr(cfg, "summary_capacity", 4096),
        impact_run_capacity=getattr(cfg, "impact_run_capacity", 4096),
        capture_substeps=work or capture,
        substep_force_capacity=getattr(cfg, "substep_force_capacity",
                                       capacity))
    if capture:
        options["tolerate_invalid"] = True
    return options


def configure_recorder(sim, cfg):
    """Register before model construction fires PHYSICS_READY."""
    from sensetwin.sim.backends.newton_contact_force import configure
    from sensetwin.sim.backends.newton_contact_snapshot import (
        LatestContactRecorder,
    )

    physics = getattr(sim, "physics", None)
    if physics is not None:
        sim.physics = configure(physics)
    return LatestContactRecorder(**recorder_options(cfg))


@configclass
class AutomaticContactCfg:
    """Declare contact identities by scene label, before model ids exist.

    ``None`` on ``SensorsCfg`` disables capture without importing a recorder.
    Shape and body mappings name acoustic members; external and ignored
    labels must not name members. The optional frame maps world coordinates
    into the capture group's frame. Body transforms are serializable records
    converted to validated ``FrameTransform`` values only at capture time.
    """

    shape_members: dict[str, str] = field(default_factory=dict)
    body_members: dict[str, str] = field(default_factory=dict)
    external_shapes: tuple[str, ...] = ()
    ignored_shapes: tuple[str, ...] = ()
    external_radii_m: dict[str, float] = field(default_factory=dict)
    body_to_member: dict[str, dict] = field(default_factory=dict)
    establish_force_n: float = 1.0
    release_force_n: float = 0.1
    establish_speed_m_s: float = 0.05
    min_duration_s: float = 0.02
    release_duration_s: float = 0.02
    capture_radius_m: float = 0.01
    preload_window_s: float = 0.02
    world_frame: dict | None = None
    summary_capacity: int = 4096
    impact_run_capacity: int = 4096
    capture_substeps: bool = False
    rigid_work: str = 'off'
    substep_force_capacity: int = 262144
    impact_closing_speed_m_s: float = 0.05
    impact_normal_impulse_ns: float = 0.01
    impact_peak_force_n: float = 10.0
    macro_separation_s: float = 0.02
    friction_slip_epsilon_m_s: float = 0.0
    graph_rotation_drift_deg: float = 15.0
    graph_normal_drift_deg: float = 10.0
    graph_position_drift_m: float | None = None
    derive_geometry_limits: bool = True
    rigid_cuboids: tuple[tuple[str, str], ...] = ()

    def runtime_policy(self):
        """Build the validated runtime policy only when capture is enabled."""
        from sensetwin.sensors.audio.automatic_contact_model import (
            AutomaticContactPolicy,
        )

        frame = _group_frame(self.world_frame)
        return AutomaticContactPolicy(
            establish_force_n=self.establish_force_n,
            release_force_n=self.release_force_n,
            establish_speed_m_s=self.establish_speed_m_s,
            min_duration_s=self.min_duration_s,
            release_duration_s=self.release_duration_s,
            capture_radius_m=self.capture_radius_m,
            preload_window_s=self.preload_window_s,
            group_frame=frame,
            impact_closing_speed_m_s=self.impact_closing_speed_m_s,
            impact_normal_impulse_ns=self.impact_normal_impulse_ns,
            impact_peak_force_n=self.impact_peak_force_n,
            macro_separation_s=self.macro_separation_s,
            friction_slip_epsilon_m_s=self.friction_slip_epsilon_m_s,
            graph_rotation_drift_deg=self.graph_rotation_drift_deg,
            graph_normal_drift_deg=self.graph_normal_drift_deg,
            graph_position_drift_m=self.graph_position_drift_m,
            derive_geometry_limits=self.derive_geometry_limits,
        )

    def __post_init__(self) -> None:
        if not isinstance(self.derive_geometry_limits, bool):
            raise ValueError("derive_geometry_limits must be a bool")
        _mapping_labels(self.shape_members, "shape_members")
        _mapping_labels(self.body_members, "body_to_member")
        _shape_labels(self.external_shapes, "external_shapes")
        _shape_labels(self.ignored_shapes, "ignored_shapes")
        _radii(self.external_radii_m)
        _external_coverage(self)
        _external_overlap(self)
        _summary_capacity(self.summary_capacity)
        _summary_capacity(self.impact_run_capacity)
        _summary_capacity(self.substep_force_capacity)
        self._validate_capture()

    def _validate_capture(self):
        if not isinstance(self.capture_substeps, bool):
            raise ValueError("capture_substeps must be a bool")
        if set(self.body_to_member) != set(self.body_members.values()):
            raise ValueError(
                "body_to_member must cover exactly the acoustic members")
        self.body_to_member = _transform_records(self.body_to_member)


def _summary_capacity(value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError("contact capacity must be a finite positive integer")


def _mapping_labels(values: dict[str, str], name: str) -> None:
    for label, member in values.items():
        _label(label, name)
        _label(member, f"{name} member")
        if member == -1:
            raise ValueError(f"{name} cannot map the static member id -1")


def _shape_labels(values: tuple[str, ...], name: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{name} labels must be unique")
    for label in values:
        _label(label, name)


def _label(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} labels must be non-empty strings")


def _transform_records(records: dict[str, dict]) -> dict[str, dict]:
    normalized = {}
    for member, record in records.items():
        if not isinstance(record, dict):
            raise ValueError("body transforms must be plain records")
        normalized[member] = {
            "position_m": tuple(record.get("position_m", (0.0, 0.0, 0.0))),
            "quaternion_world_xyzw": tuple(record.get(
                "quaternion_world_xyzw", (0.0, 0.0, 0.0, 1.0))),
        }
    return normalized


def _group_frame(record: dict | None):
    if record is None:
        return None
    from sensetwin.sensors.audio.newton_contact import GroupFrame

    return GroupFrame(
        origin_world_m=record.get("origin_world_m", (0.0, 0.0, 0.0)),
        world_to_group_rotation=record.get("world_to_group_rotation"),
    )


def _radii(values: dict[str, float]) -> None:
    for label, radius in values.items():
        _label(label, "external_radii_m")
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("external radii must be finite and positive")


def _external_coverage(cfg: AutomaticContactCfg) -> None:
    external, ignored = set(cfg.external_shapes), set(cfg.ignored_shapes)
    if set(cfg.external_radii_m) != external:
        raise ValueError("external_radii_m must cover exactly external_shapes")


def _external_overlap(cfg: AutomaticContactCfg) -> None:
    external, ignored = set(cfg.external_shapes), set(cfg.ignored_shapes)
    if external & ignored:
        raise ValueError("external and ignored shapes overlap")
    if (external | ignored) & set(cfg.shape_members):
        raise ValueError("external/ignored shapes overlap member shapes")
