"""Causal observations from extraction for physics."""
from __future__ import annotations

import math

import numpy as np
from dataclasses import dataclass, field

from .acoustic_frame import AcousticFrame
from .contact_record import ContactRecord
from .contact_work import ContactPointEvent
from .point_binding import Binding
from .friction_source import (
    ContinuousFrictionSource, validate_friction_sources,
)
from .observation_validation import (
    validate_observation_contact,
)


@dataclass(frozen=True)
class RobotSourceSlot:
    """Provenance for a robot source, without resolving it into a contact."""

    source_id: str
    object_id: str
    port: str
    time_s: float
    provenance: str

    def __post_init__(self) -> None:
        _check_source_identity(self)
        if not math.isfinite(self.time_s) or self.time_s < 0.0:
            raise ValueError(
                "Robot source time must be finite and non-negative"
            )


def _check_source_identity(source: RobotSourceSlot) -> None:
    for name, value in (
        ("source_id", source.source_id),
        ("object_id", source.object_id),
        ("port", source.port),
        ("provenance", source.provenance),
    ):
        _check_source_name(name, value)


def _check_source_name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Robot source {name} must be a non-empty string")


def _check_event_id(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("shared_event_id must be a non-empty string")


@dataclass
class DiscreteStrikeEvent:
    """One strike and the contact it caused, when one was measured."""

    time_s: float
    energy_j: float
    v_impact_m_s: float | None = None
    tau_c_s: float | None = None
    rel_r_xy_m: float = 0.0
    rel_dz_m: float = 0.0
    rel_dx_m: float = 0.0
    rel_dy_m: float = 0.0
    position_m: tuple[float, float, float] | None = None
    event_role: str = "primary"
    contact_kd: float | None = None
    contact: ContactRecord | None = None
    shared_event_id: str | None = None

    def __post_init__(self):
        if self.shared_event_id is not None:
            _check_event_id(self.shared_event_id)

    @property
    def measured_load(self) -> tuple[float, float, float] | None:
        """The measured contact as the legacy (impulse, duration, peak)."""
        return self.contact.measured_load if self.contact else None

    @property
    def load_intervals(self) -> tuple[tuple[float, ...], ...]:
        """The measured contact as legacy load intervals."""
        return self.contact.load_intervals if self.contact else ()

    @property
    def port_id(self) -> str:
        """The ported body's place, when the contact names one."""
        return self.contact.port_b if self.contact else ""


@dataclass
class CausalSceneObservation:
    mechanism_kind: str
    duration_s: float
    n_samples: int
    seed: int
    verified_non_contact: bool = False
    # Material & true 3D geometry read from simulation scene
    primary_material: str = "wood_medium"
    secondary_material: str = "wood_medium"
    slide_surface_material: str = ""
    mass_kg: float = 0.10
    target_mass_kg: float | None = 0.08
    char_length_m: float = 0.055
    target_char_length_m: float = 0.050
    support_length_m: float = 0.350
    rolling_radius_m: float = 0.030
    disc_thickness_m: float = 0.006
    vessel_radius_m: float = 0.036
    vessel_height_m: float = 0.120
    vessel_floor_thickness_m: float = 0.003
    box_dims_m: tuple[float, float, float] = (0.18, 0.14, 0.10)
    neck_radius_m: float = 0.0105
    neck_length_m: float = 0.024
    cavity_volume_m3: float = 1.65e-4
    seal_pressure_scale: float = 1.0
    contact_kd: float | None = None
    contact_mu: float | None = None
    viscosity_cst: float = 1.05
    slide_submode: str = "planar"  # "planar", "ridged_scrape", ...
    fluid_submode: str = "stir"  # "stir", "wall_stir", ...
    granular_submode: str = "scoop"  # "water_plunge", "shake_pour", ...
    soft_submode: str = "fabric_rub"  # "fabric_rub", "fabric_drape", ...
    joint_submode: str = "hinge"  # "hinge", "wood_drawer", ...
    # Sample-rate (48 kHz) causal continuous streams
    load_n_48k: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64))
    travel_speed_48k: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64))
    slip_speed_48k: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64))
    angular_speed_48k: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64))
    power_w_48k: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64))
    aux_power_w_48k: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64))
    grain_rate_hz_48k: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64))
    flow_mod_48k: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64))
    bubble_rate_48k: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64))
    fill_fraction_48k: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64))
    vessel_cup_mix: float = 0.0
    submerged_mask_48k: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=bool))
    # Discrete causal events
    events: list[DiscreteStrikeEvent] = field(default_factory=list)
    droplet_events: list[tuple[float, float, float]] = field(
        default_factory=list)
    provenance_note: str = ""
    specimen_dims_m: tuple[float, float, float] | None = None
    support_dims_m: tuple[float, float, float] | None = None
    table_dims_m: tuple[float, float, float] | None = None
    lid_thickness_m: float = 0.0045
    table_material: str = ""
    mount_damping_ns_m: float = 0.0
    specimen_radius_m: float | None = None
    grain_rate_scale: float = 1.0
    primary_geometry_basis: str = ""
    support_indentation_modulus_pa: float | None = None
    support_flexural_modulus_pa: float | None = None
    rail_spacing_m: float | None = None
    rail_sep_axis: int = 0
    rail_radius_m: float | None = None
    fixture_thickness_m: float | None = None
    fixture_footprint_m: tuple[float, float] | None = None
    fixture_offset_m: tuple[float, float] = (0., 0.)
    fixture_mass_kg: float = 0.
    secondary_geometry_basis: str = ""
    primary_shape: str = ""
    secondary_shape: str = ""
    primary_dims_m: tuple[float, float, float] | None = None
    secondary_dims_m: tuple[float, float, float] | None = None
    primary_radius_m: float | None = None
    secondary_radius_m: float | None = None
    primary_is_static: bool = False
    secondary_is_static: bool = False
    secondary_is_modal_mass: bool = False
    secondary_total_mass_kg: float | None = None
    reduced_contact_radius_m: float | None = None
    support_table_material: str = ""
    support_boundary_b: str = ""
    mount_damping_override: float | None = None
    mat_thickness_m: float | None = None
    is_rolling_cascade: bool = False
    slide_body_is_secondary: bool = False
    slide_mu_override: float | None = None
    rolling_friction_m: float | None = None
    source_damping_scale: float | None = None
    separate_slide_surface: bool = False
    slide_dims_m: tuple[float, float, float] | None = None
    scene_bodies: dict = field(default_factory=dict)
    contact_materials: dict = field(default_factory=dict)
    source_body_material: str = ""
    receiver_body_material: str = ""
    jet_fall_m: float | None = None
    grain_radius_m: float | None = None
    grain_mass_kg: float | None = None
    sim_grain_radius_m: float | None = None
    sim_grain_mass_kg: float | None = None
    beam_dims_m: tuple[float, float, float] | None = None
    beam_damping_ns_m: float | None = None
    initial_contact_load_n: float | None = None
    bowl_curvature_m: float | None = None
    joint_radius_m: float | None = None
    rail_load_n_48k: np.ndarray = field(default_factory=lambda: np.zeros(0))
    seam_fraction_48k: np.ndarray = field(default_factory=lambda: np.zeros(0))
    seam_panel_materials: tuple[str, ...] = ()
    seam_panel_mu: tuple[float, ...] = ()
    seam_panel_kd: tuple[float | None, ...] = ()
    seam_state_48k: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int8))
    thread_pitch_m: float = 0.
    spring_stiffness_n_m: float | None = None
    spring_damping_ns_m: float | None = None
    spring_moving_mass_kg: float | None = None
    spring_face_dims_m: tuple[float, float, float] | None = None

    # Geometry provenance: how each contact body's shape was resolved.
    primary_shape_source: str = ""
    secondary_shape_source: str = ""
    audit_geometry: bool = False
    geometry_audit: tuple[str, ...] = ()
    # Authored assembly graph; absent on every telemetry-driven observation.
    assembly_spec: object | None = None
    group_objects: tuple[object, ...] = ()
    group_holds: tuple[object, ...] = ()
    group_loads: tuple[object, ...] = ()
    group_preloads: tuple[object, ...] = ()
    group_object_frames: tuple[object, ...] = ()
    group_supports: tuple[object, ...] = ()
    group_support_preloads: tuple[object, ...] = ()
    group_auto_measured: bool = False
    robot_source: RobotSourceSlot | None = None
    microphones: tuple[object, ...] = ()
    microphone_frames: tuple[object, ...] = ()
    # Optional world-to-group transform; absence preserves identity behavior.
    acoustic_frame: AcousticFrame | None = None
    # Independent pair sources; absence preserves all legacy scalar channels.
    friction_sources: tuple[ContinuousFrictionSource, ...] = ()
    contact_mu_source: str = ""
    contact_points: ContactPointEvent | None = None
    point_bindings: tuple[Binding, ...] = ()
    microphone_seed: int | None = None

    def __post_init__(self) -> None:
        validate_friction_sources(self.friction_sources)
        if self.contact_points is not None and len(self.friction_sources) != 1:
            raise ValueError("contact points require one friction segment")
        if self.contact_points is not None and self.point_bindings:
            raise ValueError("cannot combine automatic and isolated points")
        validate_observation_contact(self)
