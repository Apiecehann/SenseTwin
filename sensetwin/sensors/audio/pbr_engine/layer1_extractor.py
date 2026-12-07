"""Project simulation telemetry, authored geometry and interface materials onto acoustic observations."""
from __future__ import annotations

import ast
import csv
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
import os
from numbers import Real
from pickle import UnpicklingError
from zipfile import BadZipFile
from pathlib import Path
import re
import sys
from typing import Any
import zlib

import numpy as np
from scipy.signal import lfilter

from .evidence_geometry import (apply_scene_geometry, archived_assets, bearing_radius, config_document, contact_pair_names, material_name, rail_fixture_fields, runtime_joint_drives,
                                contact_parameters, funnel_head, receiver_floor_dims, rigid_fields, scene_bodies,
                                tabletop_material_name, tread_at_point, seam_fraction, seam_panels)
from .si_materials import resolve_si_material
from .sim_bridge import fluid_viscosity_from_metadata, infer_coarse_dem_rate_scale

SR = 48000
_MM_COLLIDER_RE = re.compile(r"r\s*=\s*(\d+(?:\.\d+)?)\s*mm.*?h\s*=\s*(\d+(?:\.\d+)?)\s*mm", re.IGNORECASE)
_SLIDE_PROFILE_RE = re.compile(r'slide_profile_m\s*=\s*"(\[[^\"]+\])"')


@dataclass
class DiscreteStrikeEvent:
    time_s: float
    energy_j: float
    v_impact_m_s: float | None = None
    tau_c_s: float | None = None
    rel_r_xy_m: float = 0.0
    rel_dz_m: float = 0.0
    rel_dx_m: float = 0.0
    rel_dy_m: float = 0.0
    event_role: str = "primary"
    contact_kd: float | None = None
    measured_load: tuple[float,float,float] | None = None
    load_intervals: tuple[tuple[float,float,float,float], ...] = ()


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
    contact_mu: float = 0.35
    viscosity_cst: float = 1.05
    slide_submode: str = "planar"  # "planar", "ridged_scrape", "seam_cross", "abrasive", "soft_wipe", "brush_sweep", "stylus", "spatula", "wood_spin"
    fluid_submode: str = "stir"  # "stir", "wall_stir", "pour", "fill", "slosh", "viscous_lift", "shake_pour", "object_drop", "surface_slap"
    granular_submode: str = "scoop"  # "water_plunge", "shake_pour", "scoop", "mineral_pour", "fine_funnel", "cup_shake", "tray_roll", "block_drop"
    soft_submode: str = "fabric_rub"  # "fabric_rub", "fabric_drape", "fabric_fold", "dough_roll", "paper_tear", "cardboard_score", "wood_fan_snap", "polymer_crinkle", "open_cell_foam", "yarn_creak", "adhesive_peel", "velcro_rip", "rope_snap", "porcelain_crush", "wood_cleave", "crisp_fruit_slice", "slice_board_sweep"
    joint_submode: str = "hinge"  # "hinge", "wood_drawer", "screw_thread", "mortise_lock", "interference_plug", "cork_bottle", "ratchet_pawl", "tape_measure", "spring_latch", "cantilever_pluck"
    # Sample-rate (48 kHz) causal continuous streams
    load_n_48k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    travel_speed_48k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    slip_speed_48k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    angular_speed_48k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    power_w_48k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    aux_power_w_48k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    grain_rate_hz_48k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    flow_mod_48k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    bubble_rate_48k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    fill_fraction_48k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    vessel_cup_mix: float = 0.0
    submerged_mask_48k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    # Discrete causal events
    events: list[DiscreteStrikeEvent] = field(default_factory=list)
    droplet_events: list[tuple[float, float, float]] = field(default_factory=list)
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
    fixture_footprint_m: tuple[float,float] | None = None
    fixture_offset_m: tuple[float,float] = (0.,0.)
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
    beam_dims_m: tuple[float,float,float] | None = None
    beam_damping_ns_m: float | None = None
    initial_contact_load_n: float | None = None
    bowl_curvature_m: float | None = None
    joint_radius_m: float | None = None
    rail_load_n_48k: np.ndarray = field(default_factory=lambda: np.zeros(0))
    seam_fraction_48k: np.ndarray = field(default_factory=lambda: np.zeros(0))
    seam_panel_materials: tuple[str, ...] = ()
    seam_panel_mu: tuple[float, ...] = ()
    seam_panel_kd: tuple[float | None, ...] = ()
    seam_state_48k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    thread_pitch_m: float = 0.
    spring_stiffness_n_m: float | None = None
    spring_damping_ns_m: float | None = None
    spring_moving_mass_kg: float | None = None
    spring_face_dims_m: tuple[float, float, float] | None = None


def _causal_zoh_at(t_src: np.ndarray, v_src: np.ndarray, t_q: np.ndarray) -> np.ndarray:
    if len(t_src) == 0 or len(t_q) == 0:
        return np.zeros(len(t_q), dtype=np.float64)
    idx = np.searchsorted(t_src, t_q, side="right") - 1
    out = v_src[np.clip(idx, 0, len(v_src) - 1)].astype(np.float64, copy=True)
    out[idx < 0] = 0.0
    return out


def _causal_hold_to_48k(times_s: np.ndarray, values: np.ndarray, n_samples: int, sr: int = SR, *, pre_val: float = 0.0) -> np.ndarray:
    t = np.asarray(times_s, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if len(t) == 0 or len(v) == 0 or n_samples <= 0:
        return np.full(max(0, int(n_samples)), float(pre_val), dtype=np.float64)
    if len(t) != len(v):
        raise ValueError(f"Mismatched time/value lengths in _causal_hold_to_48k: {len(t)} vs {len(v)}")
    if not np.all(np.isfinite(t)) or (len(t) > 1 and np.any(np.diff(t) < 0.0)):
        raise ValueError("Timestamps in _causal_hold_to_48k must be finite and non-decreasing")
    v_clean = np.where(np.isfinite(v), v, 0.0)
    q = np.arange(n_samples, dtype=np.float64) / float(sr)
    idx = np.searchsorted(t, q, side="right") - 1
    out = v_clean[np.clip(idx, 0, len(v_clean) - 1)].astype(np.float64, copy=True)
    out[idx < 0] = float(pre_val)
    return out


def _causal_one_pole_lp(x: np.ndarray, tau_s: float, sr: int = SR) -> np.ndarray:
    if len(x) == 0 or tau_s <= 0.0:
        return x.copy()
    alpha = 1.0 - math.exp(-1.0 / max(tau_s * sr, 1.0))
    return lfilter([alpha], [1.0, -(1.0 - alpha)], x)


def _release_contact_work(watts, active, tau_s):
    """Spend metered work over sustained contact and discard credit on release."""
    result = np.zeros_like(watts)
    edges = np.flatnonzero(np.diff(active.astype(np.int8), prepend=0, append=0))
    for start, stop in edges.reshape(-1, 2):
        result[start:stop] = _causal_one_pole_lp(watts[start:stop], tau_s)
    return result


def _partition_contact_meter(watts, events, release_s):
    """Reserve event joules before releasing continuous work from a causal reservoir."""
    residual = np.empty_like(watts)
    alpha = -math.expm1(-1/(SR*release_s))
    pole = 1.-alpha
    state = 0.  # filter state in watts; state/alpha is unspent sample work
    start = 0
    funded = []
    for event in sorted(events, key=lambda e: e.time_s):
        at = int(round(event.time_s*SR))
        if not 0 <= at < len(watts):
            continue
        if at > start:
            residual[start:at], final = lfilter([alpha], [1., -pole], watts[start:at], zi=[state])
            state = final[0]
        # State includes carried credit. Multiple events at one sample see
        # the same arrival exactly once through the residual filter state.
        available = max(0., watts[at]+state/alpha)
        debit = min(available, event.energy_j*SR)
        if debit > 0:
            ratio = math.sqrt(debit/(event.energy_j*SR))
            velocity = None if event.v_impact_m_s is None else event.v_impact_m_s*ratio
            funded.append(replace(event, energy_j=debit/SR, v_impact_m_s=velocity))
        state -= alpha*debit
        start = at
    if start < len(watts):
        residual[start:], _ = lfilter([alpha], [1., -pole], watts[start:], zi=[state])
    return np.maximum(residual, 0.), funded


def _deterministic_physical_seed(
    setup_tokens: Any = None,
    *legacy_args: Any,
) -> int:
    """Compute a strictly causal deterministic seed purely from immutable initial setup.

    Never depends on clip duration, sample count, future telemetry values, or task/variant labels.
    """
    if isinstance(setup_tokens, (int, float)) and legacy_args:
        # Backward-compatible signature guard: ignore duration/telemetry suffix arguments.
        sig = ("physical_setup",)
    else:
        sig = setup_tokens if setup_tokens is not None else ("physical_setup",)
    return 2026 + (zlib.crc32(repr(sig).encode("utf-8")) % 10000)


def _compress_heavy_load(load_arr: np.ndarray, knee_n: float = 5.0) -> np.ndarray:
    """Logarithmic heavy-preload compression above `knee_n` so rail/groove slides never clip while preserving light strokes."""
    if not math.isfinite(knee_n) or knee_n <= 0.0:
        raise ValueError(f"knee_n must be finite and positive, got {knee_n!r}")
    ld = np.maximum(np.where(np.isfinite(load_arr), np.asarray(load_arr, dtype=np.float64), 0.0), 0.0)
    return np.where(ld > knee_n, knee_n * (1.0 + np.log(np.maximum(ld / knee_n, 1.0))), ld)


def causal_debounce_sliding_load(
    times_s: np.ndarray,
    raw_load_n: np.ndarray,
    slip_speed_m_s: np.ndarray,
    contact_gap_m: np.ndarray | None,
    gap_tol_m: float = 0.0018,
    liftoff_gap_m: float = 0.0020,
    hold_tau_s: float = 0.260,
    motion_threshold: float | np.ndarray = 0.0025,
) -> tuple[np.ndarray, np.ndarray]:
    """Same-pair causal contact-gap debouncing & penalty-flicker smoothing for continuous friction.

    Eliminates 15..30 Hz PhysX penalty-contact sawtooth modulation (50% zero-load penalty flicker)
    via causal asymmetric slew while `gap <= gap_tol_m`, while cutting excitation IMMEDIATELY to 0.0
    upon verified separation (`gap > liftoff_gap_m`).
    """
    n = len(times_s)
    out_load = np.zeros(n, dtype=np.float64)
    bridged = np.zeros(n, dtype=bool)
    if n == 0:
        return out_load, bridged

    had_real_load = False
    trailing_load = 0.0
    dropout_frames = 0
    last_t = float(times_s[0])
    moving = np.isfinite(slip_speed_m_s) & (np.abs(slip_speed_m_s) > motion_threshold)

    for k in range(n):
        tk = float(times_s[k])
        dt = max(tk - last_t, 1.0e-4)
        last_t = tk
        raw_val = float(raw_load_n[k])
        raw_ld = max(raw_val, 0.0) if math.isfinite(raw_val) else 0.0
        ld = raw_ld
        gap_measured = contact_gap_m is not None and math.isfinite(float(contact_gap_m[k]))
        gap = float(contact_gap_m[k]) if gap_measured else (0.0 if raw_ld > 0.02 else 0.05)

        # Verified separation takes precedence over residual sub-threshold contact noise.
        if gap_measured and gap > liftoff_gap_m and raw_ld <= 0.25:
            had_real_load = False
            trailing_load = 0.0
            dropout_frames = 0
            out_load[k] = 0.0
            continue
        if raw_ld > 0.16:
            dropout_frames = 0
            if not had_real_load or trailing_load <= 0.05:
                trailing_load = ld
            else:
                alpha_up = 1.0 - math.exp(-dt / 0.040)
                alpha_dn = 1.0 - math.exp(-dt / 0.150)
                a_slew = alpha_up if ld >= trailing_load else alpha_dn
                trailing_load += a_slew * (ld - trailing_load)
            had_real_load = True
            out_load[k] = trailing_load
        elif had_real_load and moving[k] and (
            (gap_measured and gap <= gap_tol_m)
            or (not gap_measured and dropout_frames < 2)
        ):
            dropout_frames += 1
            trailing_load *= math.exp(-dt / max(hold_tau_s, 0.040))
            out_load[k] = trailing_load
            bridged[k] = True
        else:
            dropout_frames += 1
            trailing_load *= math.exp(-dt / 0.025)
            out_load[k] = ld

    return out_load, bridged


def _extract_usda_span_m(usda_path: Path) -> float | None:
    if not usda_path.is_file():
        return None
    full_txt = usda_path.read_text(encoding="utf-8", errors="ignore")
    m = _SLIDE_PROFILE_RE.search(full_txt)
    if m:
        try:
            pts = ast.literal_eval(m.group(1))
            if isinstance(pts, (list, tuple)) and len(pts) >= 2:
                coords = []
                for pt in pts:
                    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                        return None
                    x, y = float(pt[0]), float(pt[1])
                    if not (math.isfinite(x) and math.isfinite(y)):
                        return None
                    coords.append((x, y))
                arc = sum(
                    math.hypot(coords[i + 1][0] - coords[i][0], coords[i + 1][1] - coords[i][1])
                    for i in range(len(coords) - 1)
                )
                if math.isfinite(arc) and arc > 0.02:
                    return float(arc)
        except (ValueError, SyntaxError, TypeError, IndexError):
            return None
    return None


def _find_evidence_files(canonical_root: Path, row: dict[str, Any]) -> dict[str, Path]:
    if isinstance(row.get("evidence_files"), dict):
        return {k: Path(v) for k, v in row["evidence_files"].items() if v and Path(v).is_file()}

    scene_id = str(row.get("id", ""))
    variant = str(row.get("evidence_variant") or row.get("variant", ""))
    ev_dir = Path(row["evidence_dir"]) if row.get("evidence_dir") else (canonical_root / scene_id / "evidence")
    if not ev_dir.is_dir() and row.get("video"):
        vid_ev = Path(str(row["video"])).resolve().parent / "evidence"
        if vid_ev.is_dir():
            ev_dir = vid_ev
    if len(variant) != 1 and row.get("video"):
        v_stem = Path(str(row["video"])).stem.split("_")[0]
        if len(v_stem) == 1 and v_stem.isalpha():
            variant = v_stem

    found: dict[str, Path] = {}
    if not ev_dir.is_dir():
        return found
    cfg_p = ev_dir / f"{variant}_config.json" if variant else Path("/nonexistent_cfg.json")
    if cfg_p.is_file():
        found["config_json"] = cfg_p
    else:
        tmpl_cfgs = sorted(ev_dir.glob("*_config.json"))
        if tmpl_cfgs:
            found["scene_template_config"] = tmpl_cfgs[0]
    proto_p = ev_dir / f"{variant}_protocol.json" if variant else Path("/nonexistent_proto.json")
    if proto_p.is_file():
        found["protocol_json"] = proto_p
    exact_var_p = ev_dir / f"{variant}.json" if variant else Path("/nonexistent_var.json")
    if exact_var_p.is_file():
        found["variant_json"] = exact_var_p
    for p in (sorted(ev_dir.glob(f"{variant}_*")) if variant else []):
        if p.name.endswith("_states.npz"):
            found["states_npz"] = p
        elif p.name.endswith("_wave_e.json"):
            found["recording_window"] = p
        elif p.name.endswith("_control_trace.json"):
            found["control_trace"] = p
        elif p.name.endswith("_motion.csv"):
            found["motion_csv"] = p
        elif p.name.endswith("_motion.json"):
            found["motion_json"] = p
        elif p.name.endswith("_appearance.json"):
            found["appearance_json"] = p
        elif p.suffix == ".json" and not any(
            p.name.endswith(s)
            for s in ("_config.json", "_control_trace.json", "_protocol.json", "_summary.json", "_appearance.json", "_motion.json", "_trajectory.json", "_wave_e.json")
        ):
            found["variant_json"] = p
    spec_p = ev_dir / "physical_spec.json"
    if spec_p.is_file():
        found["spec_json"] = spec_p
        source = json.loads(spec_p.read_text(encoding="utf8"))
        selected = source.get("variants", {}).get(variant, {})
        for field, key, sha_field in (
            ("evidence_json", "variant_json", "evidence_json_sha256"),
            ("states_npz", "states_npz", "states_npz_sha256"),
        ):
            filename = selected.get(field)
            if filename and (ev_dir / filename).is_file():
                cand = ev_dir / filename
                digest = selected.get(sha_field)
                if digest and hashlib.sha256(cand.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"{field} checksum differs from the physical specification")
                found[key] = cand
    return found


def _measured_contact_loads(selected, evidence):
    """Read the signed normal-load meter for each captured control interval."""
    name = selected.get("evidence_csv")
    if not name:
        return {}
    for key in ("spec_json","states_npz"):
        if key not in evidence:
            continue
        source = evidence[key].parent / name
        if not source.is_file():
            continue
        digest = selected.get("evidence_csv_sha256")
        if digest and hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError("Contact CSV checksum differs from the physical specification")
        with source.open(encoding="utf-8-sig",newline="") as stream:
            rows = csv.DictReader(stream)
            if {"sample","impulse_n_s","loaded_duration_s","peak_force_n","interval_start_s"} <= set(rows.fieldnames or ()):
                return {int(r["sample"]):(float(r["impulse_n_s"]),float(r["loaded_duration_s"]),
                                          float(r["peak_force_n"]),float(r["interval_start_s"]),
                                          max(0.,-float(r.get("centre_gap_m") or 0)))
                        for r in rows if float(r["loaded_duration_s"]) > 0}
    return {}


_ADAPTER_CACHE: dict[str, Any] = {}
_FLUID_SHA_CACHE: dict[str, dict[str, dict[str, Any]]] = {}
_SOURCE_SHA_CACHE: dict[str, dict[str, Path]] = {}
_ELASTIC_SHA_CACHE: dict[str, dict[str, dict[str, Any]]] = {}
_ARRIVAL_SHA_CACHE: dict[str, dict[str, list[dict[str, Any]]]] = {}


def _resolve_verified_driver_path(canonical_root: Path, row: dict[str, Any]) -> Path:
    """Always prefer the verified 3D simulation driver (`canonical_root / driver_rel`), remaining 100% invariant under Gate 1B anonymization."""
    resolved: Path | None = None
    drv_rel = str(row.get("driver_rel") or "")
    if drv_rel:
        cand_rel = canonical_root / drv_rel
        if cand_rel.is_file():
            resolved = cand_rel
    if resolved is None:
        drv_p = Path(str(row["driver"]))
        drv_posix = drv_p.as_posix()
        if "/outputs/omnisense/canonical/drivers/" in drv_posix:
            cand_ver = canonical_root / "drivers" / drv_p.parent.name / drv_p.name
            if cand_ver.is_file():
                resolved = cand_ver
        if resolved is None:
            resolved = drv_p
    expected_sha = str(row.get("driver_sha256") or "").strip().lower()
    if expected_sha and resolved.is_file():
        actual_sha = hashlib.sha256(resolved.read_bytes()).hexdigest().lower()
        if actual_sha != expected_sha:
            raise ValueError(f"Driver SHA-256 mismatch for {resolved}: expected {expected_sha}, got {actual_sha}")
    return resolved


def _contact_mechanisms_root() -> Path | None:
    """Optional external benchmark data root configured via `SENSETWIN_SONIC_BENCH_ROOT`."""
    raw = os.environ.get("SENSETWIN_SONIC_BENCH_ROOT") or os.environ.get("SENSETWIN_CONTACT_MECHANISMS_ROOT")
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


def _default_asset_root(anchor: Path) -> Path | None:
    """Resolve an external asset root via `SENSETWIN_ASSET_ROOT` or an ancestor carrying `assets/models`."""
    raw = os.environ.get("SENSETWIN_ASSET_ROOT")
    if raw:
        p = Path(raw)
        if p.is_dir():
            return p
    for parent in (anchor, *anchor.parents):
        if (parent / "assets" / "models").is_dir():
            return parent
    repo_root = Path(__file__).resolve().parents[4]
    return repo_root if (repo_root / "assets").is_dir() else None


def _lookup_source_json_by_sha(canonical_root: Path, source_sha256: str) -> dict[str, Any] | None:
    """Resolve `variant.json` or `*_trajectory.json` purely by `physical_source_sha256` (zero task-ID / variant / video_sha dependency)."""
    if not source_sha256:
        return None
    ck = str(canonical_root)

    def _scan_sources() -> dict[str, Path]:
        smap: dict[str, Path] = {}
        roots = [canonical_root]
        base = _contact_mechanisms_root()
        if base is not None:
            def_can = base / "channel-release/verified-simulation"
            if def_can.is_dir() and def_can != canonical_root:
                roots.append(def_can)
        for rt in roots:
            for pat in ("*.json", "*/*.json", "*/*/*.json", "*/*/evidence/*.json"):
                for jp in rt.glob(pat):
                    if jp.is_file():
                        try:
                            h = hashlib.sha256(jp.read_bytes()).hexdigest()
                            smap.setdefault(h, jp)
                        except Exception:
                            pass
        return smap

    if ck not in _SOURCE_SHA_CACHE or source_sha256 not in _SOURCE_SHA_CACHE[ck]:
        _SOURCE_SHA_CACHE[ck] = _scan_sources()
    hit = _SOURCE_SHA_CACHE[ck].get(source_sha256)
    if hit is not None and hit.is_file():
        try:
            raw = hit.read_bytes()
            if hashlib.sha256(raw).hexdigest() != source_sha256:
                _SOURCE_SHA_CACHE[ck] = _scan_sources()
                hit = _SOURCE_SHA_CACHE[ck].get(source_sha256)
                raw = hit.read_bytes() if (hit is not None and hit.is_file()) else None
            if hit is None or raw is None or hashlib.sha256(raw).hexdigest() != source_sha256:
                return None
            doc = json.loads(raw.decode("utf-8"))
            if isinstance(doc, dict):
                doc = dict(doc)
                doc["_resolved_path"] = str(hit)
                return doc
        except Exception:
            return None
    return None


def _lookup_elastic_release_by_sha(source_sha256: str, video_sha256: str, n_frames: int, directory=None) -> list[dict[str, Any]] | None:
    """Resolve measured elastic release frames (`cantilever_pluck` / `spring_button`) by content SHA256."""
    if not source_sha256 and not video_sha256:
        return None
    ck = str(directory or "default")
    if ck not in _ELASTIC_SHA_CACHE:
        emap: dict[str, dict[str, Any]] = {}
        el_dir: Path | None = Path(directory) if directory else None
        if el_dir is None:
            env_el = os.environ.get("SENSETWIN_ELASTIC_EVIDENCE_DIR")
            if env_el:
                el_dir = Path(env_el)
            else:
                base = _contact_mechanisms_root()
                el_dir = (base / "elastic-evidence") if base is not None else None
        if el_dir is not None and el_dir.is_dir():
            for ep in el_dir.glob("*.json"):
                try:
                    d = json.loads(ep.read_text(encoding="utf-8"))
                    if isinstance(d, dict) and isinstance(d.get("events"), list):
                        if d.get("source_sha256") and d.get("frames") is not None:
                            emap[f"src:{d['source_sha256']}:{int(d['frames'])}"] = d
                        if d.get("video_sha256"):
                            emap[f"vid:{d['video_sha256']}"] = d
                except Exception:
                    pass
        _ELASTIC_SHA_CACHE[ck] = emap
    emap = _ELASTIC_SHA_CACHE[ck]
    hit = emap.get(f"src:{source_sha256}:{int(n_frames)}") or emap.get(f"vid:{video_sha256}")
    return hit.get("events") if isinstance(hit, dict) else None


def _lookup_arrival_proxy_by_sha(
    video_sha256: str,
    src_json_doc: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
    row: dict[str, Any] | None = None,
    arrival_root=None,
) -> list[dict[str, Any]] | None:
    for direct_cand in (
        row.get("arrival_proxy") if isinstance(row, dict) else None,
        extra_meta.get("arrival_proxy") if isinstance(extra_meta, dict) else None,
    ):
        if isinstance(direct_cand, list) and direct_cand:
            return direct_cand
        if isinstance(direct_cand, dict) and isinstance(direct_cand.get("observations"), list):
            return direct_cand["observations"]
    for path_cand in (
        row.get("arrival_proxy_path") if isinstance(row, dict) else None,
        extra_meta.get("arrival_proxy_path") if isinstance(extra_meta, dict) else None,
    ):
        if path_cand:
            ap_ex = Path(str(path_cand))
            if ap_ex.is_file():
                try:
                    dex = json.loads(ap_ex.read_text(encoding="utf-8"))
                    if isinstance(dex, dict) and isinstance(dex.get("observations"), list):
                        return dex["observations"]
                except Exception:
                    pass
    arr_dir: Path | None = Path(arrival_root) if arrival_root else None
    if arr_dir is None:
        env_arr = os.environ.get("SENSETWIN_ARRIVAL_PROXY_ROOT")
        if env_arr:
            arr_dir = Path(env_arr)
        else:
            base = _contact_mechanisms_root()
            arr_dir = (base / "channel-release/receivers") if base is not None else None
    if arr_dir is None:
        return None
    ck = str(arr_dir.resolve())
    if ck not in _ARRIVAL_SHA_CACHE:
        amap: dict[str, list[dict[str, Any]]] = {}
        if arr_dir.is_dir():
            for ap in arr_dir.glob("*/arrival_proxy.json"):
                try:
                    d = json.loads(ap.read_text(encoding="utf-8"))
                    if isinstance(d, dict) and isinstance(d.get("observations"), list):
                        for hk in ("positions_sha256", "target_video_sha256"):
                            if d.get(hk):
                                amap.setdefault(f"{hk}:{d[hk]}", d["observations"])
                except Exception:
                    pass
        _ARRIVAL_SHA_CACHE[ck] = amap
    amap = _ARRIVAL_SHA_CACHE[ck]
    if video_sha256 and f"target_video_sha256:{video_sha256}" in amap:
        return amap[f"target_video_sha256:{video_sha256}"]
    if isinstance(src_json_doc, dict):
        if src_json_doc.get("positions_sha256"):
            hit_p = amap.get(f"positions_sha256:{src_json_doc['positions_sha256']}")
            if hit_p is not None:
                return hit_p
        if isinstance(src_json_doc.get("video_sha256"), str) and src_json_doc["video_sha256"]:
            hit_sv = amap.get(f"target_video_sha256:{src_json_doc['video_sha256']}")
            if hit_sv is not None:
                return hit_sv
    return None


def _lookup_fluid_sim_trace(
    canonical_root: Path,
    video_sha256: str,
    source_sha256: str = "",
    audit_sha256: str = "",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve 3D PBF/APIC fluid simulation trace purely by explicit `audit_path` or content SHA256."""
    cache_key = str(canonical_root)
    if cache_key not in _FLUID_SHA_CACHE:
        sha_map: dict[str, dict[str, Any]] = {}
        candidates = [canonical_root / "sim_traces/p67_real_sim.json"]
        base = _contact_mechanisms_root()
        if base is not None:
            candidates.insert(0, base / "channel-release/verified-simulation/sim_traces/p67_real_sim.json")
        for p in candidates:
            if p.is_file():
                try:
                    doc = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(doc, dict):
                        for fam_recs in doc.values():
                            if isinstance(fam_recs, dict):
                                for tr in fam_recs.values():
                                    if isinstance(tr, dict):
                                        for hk in ("audit_sha256", "source_sha256", "physical_source_sha256", "video_sha256", "motion_sha256"):
                                            if tr.get(hk):
                                                sha_map.setdefault(str(tr[hk]), tr)
                except Exception:
                    pass
        _FLUID_SHA_CACHE[cache_key] = sha_map
    smap = _FLUID_SHA_CACHE[cache_key]
    motion_sha = str(extra_meta.get("motion_sha256") or "") if isinstance(extra_meta, dict) else ""
    indexed = (
        (smap.get(video_sha256) if video_sha256 else None)
        or (smap.get(audit_sha256) if audit_sha256 else None)
        or (smap.get(source_sha256) if source_sha256 else None)
        or (smap.get(motion_sha) if motion_sha else None)
    )
    if isinstance(extra_meta, dict) and extra_meta.get("audit_path"):
        ap = Path(str(extra_meta["audit_path"]))
        if ap.is_file():
            try:
                raw_bytes = ap.read_bytes()
                if audit_sha256 and hashlib.sha256(raw_bytes).hexdigest() != audit_sha256:
                    pass
                else:
                    adoc = json.loads(raw_bytes.decode("utf-8"))
                    if isinstance(adoc, dict):
                        af = adoc.get("audit_frames") or adoc.get("frames")
                        if isinstance(af, list) and af:
                            out_doc = dict(indexed) if isinstance(indexed, dict) else {}
                            out_doc.update(adoc)
                            out_doc["audit_frames"] = af
                            return out_doc
            except Exception:
                pass
    return indexed


def compile_generic_channels(row: dict[str, Any], resources: dict[str, Any]) -> list[tuple[str, tuple[str, ...]]]:
    """Inspect generic scene channel kinds & material pairs with captions stripped (supports pre-resolved `scene_channels` for anonymized rows)."""
    if isinstance(row.get("scene_channels"), list):
        out: list[tuple[str, tuple[str, ...]]] = []
        for k, ms in row["scene_channels"]:
            if isinstance(ms, str):
                mats = (ms,) if ms else ()
            else:
                mats = tuple(str(m) for m in ms)
            out.append((str(k), mats))
        return out

    ws_env = os.environ.get("WORLDSONUS_ROOT")
    base = _contact_mechanisms_root()
    wa_root = Path(ws_env) if ws_env else ((base / "wave-a-work" / "repo") if base is not None else None)
    if wa_root is not None and wa_root.is_dir() and str(wa_root) not in sys.path:
        sys.path.insert(0, str(wa_root))
    try:
        from worldsonus.adapters.omnisense import OmniSenseAdapter

        key = str(resources.get("canonical", "")) + "|" + str(resources.get("contacts", ""))
        if key not in _ADAPTER_CACHE:
            _ADAPTER_CACHE[key] = OmniSenseAdapter(resources)
        raw_scene, _ = _ADAPTER_CACHE[key].compile(dict(row))
        return [(str(c.kind.value), tuple(str(m) for m in c.materials)) for c in raw_scene.channels]
    except Exception:
        return []


def _resolve_sidecar_paths(contacts_root: Path, row: dict[str, Any], matches=None) -> tuple[Path, Path]:
    slug = str(row.get("id", "")).replace("/", "_")
    variant = str(row.get("evidence_variant") or row.get("variant") or "")
    driver = Path(str(row.get("driver") or ""))
    stem = driver.stem.removesuffix("_driver")
    def resolve(field, suffix):
        names = (stem+suffix, f"{slug}_{variant}"+suffix)
        candidates = ([Path(row[field])] if row.get(field) else []) + [
            base/name for base in (contacts_root, driver.parent) for name in names
            if base/name != driver]
        for path in dict.fromkeys(candidates):
            try:
                if path != driver and path.is_file() and (matches is None or matches(path, field)):
                    return path
            except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, BadZipFile, UnpicklingError, OverflowError):
                continue
        return contacts_root / (".missing" + suffix)
    return resolve("contact_npz_path", ".npz"), resolve("joint_npz_path", "_joint.npz")


def _sidecar_metadata(z):
    raw = z.get("metadata")
    meta = {}
    if raw is not None:
        data = raw.item()
        meta = json.loads(data) if isinstance(data, (str, bytes)) else data
        if not isinstance(meta, dict):
            raise ValueError("Invalid sidecar metadata")
        meta = dict(meta)
    for key in ("video_sha256", "source_sha256", "trace_sha256", "selected_state_sha256",
                "first_row", "fps", "frames", "unit", "radius_m"):
        if key in z:
            value = z[key].item()
            if key in meta and value != meta[key]:
                raise ValueError(f"Conflicting sidecar {key}")
            meta[key] = value
    return meta


def _matching_window(meta, times, duration, video_sha, source_sha, first_row=None, *, timestamped=False, render_duration=None):
    # Every identity declared by the driver must be corroborated by the sidecar.
    if video_sha and meta.get("video_sha256") != video_sha:
        return False
    parents = {meta.get(key) for key in ("source_sha256", "trace_sha256", "selected_state_sha256")}
    if source_sha and source_sha not in parents:
        return False
    frames = meta.get("frames", len(times))
    if not len(times) or not isinstance(frames, Real) or not float(frames).is_integer():
        return False
    if frames < len(times):
        return False
    if not timestamped and frames > len(times):
        # A dense prefix still identifies the full recording. Never extend its
        # last force/speed into a requested portion with no recorded packets.
        fps = meta.get("fps", 30.)
        if not fps or render_duration is None or render_duration > len(times)/fps + 1.e-6:
            return False
        if duration is not None and abs(duration - len(times)/fps) <= 1/fps + 1.e-5:
            # The driver itself may have been cut along with its sidecar.
            duration = frames/fps
    source_row = meta.get("first_row")
    if source_row is not None and (not isinstance(source_row, Real) or not float(source_row).is_integer() or source_row < 0):
        return False
    if first_row is not None and source_row != first_row:
        # A subset can identify either the parent window or its first source row.
        fps = meta.get("fps")
        if not (timestamped and fps and meta.get("first_row") is not None and
                abs((meta["first_row"]-first_row) - times[0]*fps) < 1.e-4):
            return False
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0.) or times[0] < 0.:
        return False
    if duration is None:
        return True
    if timestamped:
        # Explicit packet timestamps are relative to the selected source window.
        fps = meta.get("fps")
        if fps and len(times) == frames == round(duration*fps):
            # A full dense capture must agree with both ends of its clock.
            # Partial captures may start late or omit intermediate packets.
            tolerance = .5/fps + 1.e-6
            if times[0] > tolerance or abs(times[-1] - (frames-1)/fps) > tolerance:
                return False
        return times[-1] < duration + 1.e-6
    fps = float(meta.get("fps", 30.))
    return math.isfinite(fps) and fps > 0 and abs(frames/fps-duration) <= 1/fps + 1.e-5


def _joint_linear_velocity(velocity, unit, radius):
    if not isinstance(radius, Real) or not math.isfinite(radius) or radius <= 0:
        raise ValueError("Joint radius must be positive and finite")
    if unit == "rad/s":
        return velocity*radius
    if unit == "m/s":
        return velocity
    raise ValueError(f"Unknown joint velocity unit {unit!r}")


def _keyway_kinematics(trace_path, meta, times, linear, radius, reach, socket, mass):
    """Resolve surface travel and the available work when a gripper lets go."""
    speed = linear.copy()
    available = np.full(len(times), np.inf)
    rotation_speed = np.zeros_like(speed)
    if trace_path is None or socket is None or not meta.get("fps") or "first_row" not in meta:
        return speed, rotation_speed, available
    from scipy.spatial.transform import Rotation
    rows = json.loads(trace_path.read_bytes())
    previous = None
    kinetic = 0.
    for k, t in enumerate(times):
        index = int(meta["first_row"]) + math.floor(t*meta["fps"] + 1.e-9)
        row = rows[index] if isinstance(rows, list) and 0 <= index < len(rows) else {}
        pose = np.asarray(row.get("peg_pose", []) if isinstance(row, dict) else [], dtype=float).ravel()
        if pose.size != 7 or not np.all(np.isfinite(pose)) or np.linalg.norm(pose[3:]) == 0.:
            previous = None
            kinetic = 0.
            continue
        orientation = Rotation.from_quat(pose[3:])
        # The fixture origin can lie below the bore. Horizontal distance
        # alone suffices to reject contact while still at the pickup cradle.
        if np.linalg.norm(pose[:2] - socket[:2]) > reach:
            speed[k] = 0.
            kinetic = 0.
        elif previous is not None:
            dt = t-times[k-1]
            delta = pose[:3]-previous[:3]
            angular = (Rotation.from_quat(previous[3:]).inv()*orientation).as_rotvec()/dt
            omega = np.linalg.norm(angular)
            # The depth sidecar may already include rotation. When the measured
            # angular motion dominates, use its direction in body coordinates.
            if radius*omega > abs(linear[k]):
                speed[k] = math.copysign(radius*omega, angular[np.argmax(abs(angular))])
            # Upper bound the rotating key's inertia by its bounding radius.
            next_kinetic = .5*mass*(np.dot(delta, delta)/dt**2 + (reach*omega)**2)
            jaws = np.asarray(row.get("jaw_force_n", []))
            if jaws.size and np.any(jaws > 0.):
                rotation_speed[k] = radius*omega
            if jaws.size and np.all(jaws == 0.):
                available[k] = max(0., kinetic-next_kinetic-mass*9.81*delta[2])/dt
            kinetic = next_kinetic
        previous = pose
    return speed, rotation_speed, available


def _drawer_stops(times, velocity, mass, limits, positions=None, initial=0., tolerance=0.):
    if not len(times):
        return []
    dt = np.diff(times, prepend=times[0])
    if positions is None:
        positions = initial + np.cumsum(dt*velocity)
        # A held velocity packet leaves its transition time uncertain by one
        # frame. Accumulate independent quadrature errors from those changes.
        uncertainty = np.sqrt(np.cumsum((dt*np.diff(velocity, prepend=velocity[0]))**2))
    else:
        uncertainty = np.zeros_like(times)
    events = []
    for k in range(1, len(times)):
        before, now = velocity[k-1:k+1]
        if not (abs(before) > .0012 and (abs(now) <= .0012 or before*now < 0)):
            continue
        reach = abs(before)*dt[k] + tolerance + uncertainty[k]
        if limits is not None and abs(positions[k] - limits[int(before>0)]) > reach:
            continue
        # Only the incoming speed arrested on this step can supply stop work.
        approach = abs(before) if before*now < 0 else abs(before-now)
        events.append(DiscreteStrikeEvent(float(times[k]), .5*mass*approach**2,
                                          approach, event_role="drawer_stop"))
    return events


def _native_articulation(path, body, times, source_sha, video_sha):
    """Read delivery-clock joint and solver channels, verifying the capture identity."""
    if path is None or not path.is_file():
        return {}, None
    with np.load(path, allow_pickle=False) as capture:
        meta = json.loads(str(capture["meta"].item()))
        if not (video_sha and video_sha == meta.get("video_sha256")
                and (not source_sha or source_sha == meta.get("source_sha256"))):
            return {}, None
        fps = float(meta["fps"])
        state = capture["observation__privileged.scene_state"]
        joints = capture[f"scene__{body}__joint_position"]
        if not math.isfinite(fps) or fps <= 0 or len(state) != len(joints):
            raise ValueError("Invalid native articulation clock")
        # Round only clock representation error at an exact frame boundary.
        frame = np.floor(times*fps + 1.e-9).astype(int)
        if np.any(frame < 0) or np.any(frame >= len(state)):
            raise ValueError("Driver outside native capture window")
        physics = meta["physics"]
        names = physics.get("state_channels", physics.get("metric_fields", {}))
        channels = {name: state[frame, idx] for name, idx in names.items()}
        if joints.ndim != 2 or not np.all(np.isfinite(joints[frame])) or any(
                not np.all(np.isfinite(data)) for data in channels.values()):
            raise ValueError("Non-finite or invalid native joint/contact measurements")
        if "joint_names" in meta:
            channels["joint_names"] = tuple(meta["joint_names"])
        return channels, joints[frame]


def _motion_coordinate(evidence, field):
    path = evidence.get("motion_csv")
    if path:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            frames = list(csv.DictReader(stream))
    elif evidence.get("motion_json"):
        frames = json.loads(evidence["motion_json"].read_bytes()).get("frames", [])
    else:
        frames = []
    if not frames or field not in frames[0]:
        return np.empty(0), np.empty(0)
    clock = np.array([float(f["time_s"]) for f in frames])
    coordinate = np.array([float(f[field]) for f in frames])
    if not np.all(np.isfinite(coordinate)) or not np.all(np.isfinite(clock)) or np.any(np.diff(clock) <= 0):
        raise ValueError("Invalid motion coordinate or clock")
    return clock, coordinate


def _beam_parameters(protocol):
    """Read the free span and section from the recorded simulator model."""
    dims = protocol.get("beam_dims_m")
    if isinstance(dims, (list, tuple)) and len(dims) == 3 and all(isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in dims):
        damping = protocol.get("beam_damping_ns_m")
        if isinstance(damping, bool) or not isinstance(damping, (int, float)) or not math.isfinite(damping) or damping < 0:
            damping = None
        return tuple(float(x) for x in dims), (float(damping) if damping is not None else None)
    sources = protocol.get("protocol_source")
    if not isinstance(sources, dict):
        return None, None
    for source in sources.values():
        if not isinstance(source, str) or "THICKNESS" not in source or "EI" not in source:
            continue
        try:
            nodes = ast.parse(source).body
        except SyntaxError:
            continue
        values = {
            target.id: float(node.value.value)
            for node in nodes
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and not isinstance(node.value.value, bool)
            and isinstance(node.value.value, (int, float))
            and math.isfinite(node.value.value)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        dims = tuple(values.get(key, 0.0) for key in ("L", "WIDTH", "THICKNESS"))
        if all(math.isfinite(x) and x > 0 for x in dims):
            for call in (node for root in nodes for node in ast.walk(root) if isinstance(node, ast.Call)):
                callee = ""
                if isinstance(call.func, ast.Attribute):
                    callee = call.func.attr.lower()
                elif isinstance(call.func, ast.Name):
                    callee = call.func.id.lower()
                if not any(tok in callee for tok in ("drive", "joint", "prismatic", "bend")):
                    continue
                linear_bend = any(isinstance(arg, ast.Constant) and arg.value == "linear" for arg in call.args)
                if linear_bend:
                    for kw in call.keywords:
                        if (kw.arg == "damping" and isinstance(kw.value, ast.Constant)
                                and not isinstance(kw.value.value, bool)
                                and isinstance(kw.value.value, (float, int))
                                and math.isfinite(kw.value.value)):
                            return dims, max(0.0, float(kw.value.value))
            return dims, None
    return None, None


def _deep_merge_contact_materials(base: dict | None, override: dict | None) -> dict[str, dict[str, Any]]:
    """Merge contact_materials per selector and per property so partial overrides preserve base fields."""
    merged: dict[str, dict[str, Any]] = {}
    for src in (base, override):
        if not isinstance(src, dict):
            continue
        for sel, props in src.items():
            if isinstance(props, dict):
                cur = dict(merged.get(sel) or {})
                cur.update(props)
                merged[sel] = cur
    return merged


def extract_scene_observation(
    row: dict[str, Any],
    resources: dict[str, Any],
    duration_s: float,
) -> CausalSceneObservation:
    """Extract full-timeline causal physical observation & real 3D geometry for any simulation scene row."""
    with ExitStack() as files:
        path = _resolve_verified_driver_path(Path(resources["canonical"]), row)
        driver = files.enter_context(np.load(path, allow_pickle=True))
        obs = _extract_scene(row, resources, duration_s, files, driver)
        if obs.events:
            times = np.asarray(driver["times"], dtype=np.float64)
            energies = np.asarray(driver["event_energy_j"], dtype=np.float64) if "event_energy_j" in driver.files else np.zeros_like(times)
            for attr, channels in (
                ("tau_c_s", ("contact_tau_series_s", "contact_tau_s")),
                ("v_impact_m_s", ("v_impact_m_s",)),
            ):
                values = None
                for ch in channels:
                    if ch in driver.files:
                        cand = np.asarray(driver[ch], dtype=np.float64)
                        if cand.shape == times.shape:
                            values = cand
                            break
                if values is None:
                    continue
                # Store ordered queues per rounded sample bin to preserve distinct same-bin packets
                # and match float32/float64 energies with tolerance.
                packets_by_bin: dict[int, list[tuple[float, float]]] = {}
                for t, e, v in zip(times, energies, values):
                    if math.isfinite(t) and math.isfinite(e) and e > 0.0 and math.isfinite(v) and v > 0.0:
                        packets_by_bin.setdefault(int(round(t * SR)), []).append((float(e), float(v)))
                used_idx: dict[int, set[int]] = {}
                # Reserve packets already consumed by pre-populated events so coincident
                # unpopulated events never reuse an already-assigned speed or duration.
                for event in obs.events:
                    cur_val = getattr(event, attr)
                    if cur_val is None:
                        continue
                    b = int(round(event.time_s * SR))
                    cands = packets_by_bin.get(b, ())
                    used = used_idx.setdefault(b, set())
                    best_i = None
                    for idx_p, (pe, pv) in enumerate(cands):
                        if idx_p in used:
                            continue
                        if math.isclose(pe, float(event.energy_j), rel_tol=1e-5, abs_tol=1e-12):
                            if math.isclose(pv, float(cur_val), rel_tol=1e-5, abs_tol=1e-12):
                                best_i = idx_p
                                break
                            if best_i is None:
                                best_i = idx_p
                    if best_i is not None:
                        used.add(best_i)
                for event in obs.events:
                    if getattr(event, attr) is not None:
                        continue
                    b = int(round(event.time_s * SR))
                    cands = packets_by_bin.get(b, ())
                    used = used_idx.setdefault(b, set())
                    for idx_p, (pe, pv) in enumerate(cands):
                        if idx_p in used:
                            continue
                        if math.isclose(pe, float(event.energy_j), rel_tol=1e-5, abs_tol=1e-12):
                            setattr(event, attr, pv)
                            used.add(idx_p)
                            break
        resolve_strike_kinematics(obs)
    return obs


def resolve_strike_kinematics(obs):
    """Complete missing event fields after body and particle evidence has been joined."""
    from .layer2_principled import hertz_duration, reduced_modulus

    if not obs.events:
        return
    moving = resolve_si_material(obs.primary_material)
    surface = resolve_si_material(obs.secondary_material)
    valid_events = []
    for event in obs.events:
        if not math.isfinite(event.time_s) or event.time_s < 0.0 or event.time_s >= obs.duration_s:
            continue
        if not math.isfinite(event.energy_j) or event.energy_j < 0.0:
            continue
        particle = event.event_role in {"grain", "dry_chute_grain"} or (
            obs.mechanism_kind == "granular_flow" and event.event_role == "water_slap")
        if particle:
            radius = obs.grain_radius_m or moving.grain_radius_m or 0.004
            eff_mass = obs.grain_mass_kg or (4.0 * math.pi * moving.density_kg_m3 * (radius ** 3) / 3.0)
            if obs.target_mass_kg and obs.target_mass_kg > 0 and not obs.secondary_is_static:
                eff_mass = 1.0 / (1.0 / eff_mass + 1.0 / obs.target_mass_kg)
        else:
            inv_m = 0.0
            if obs.mass_kg and obs.mass_kg > 0 and not obs.primary_is_static:
                inv_m += 1.0 / obs.mass_kg
            if obs.target_mass_kg and obs.target_mass_kg > 0 and not obs.secondary_is_static:
                inv_m += 1.0 / obs.target_mass_kg
            if inv_m <= 0.0:
                fallback_m = obs.mass_kg or obs.target_mass_kg or 0.1
                eff_mass = max(float(fallback_m), 1.0e-9)
            else:
                eff_mass = 1.0 / inv_m
            base_m = max(float(obs.mass_kg or obs.target_mass_kg or 0.1), 1.0e-9)
            radius = obs.primary_radius_m or (
                min(obs.specimen_dims_m) / 2.0
                if obs.specimen_dims_m
                else (3.0 * base_m / (4.0 * math.pi * moving.density_kg_m3)) ** (1.0 / 3.0)
            )
        if obs.spring_moving_mass_kg and event.event_role in {"jaw_snap", "button_click", "latch_snap", "pawl_click"}:
            eff_mass = obs.spring_moving_mass_kg
            if obs.spring_face_dims_m:
                radius = min(obs.spring_face_dims_m)/2
        if event.v_impact_m_s is None or (not math.isfinite(event.v_impact_m_s)) or (event.v_impact_m_s == 0.0 and event.energy_j > 0.0):
            event.v_impact_m_s = math.sqrt(2.0 * event.energy_j / eff_mass) if event.energy_j > 0.0 else 0.0
        if event.tau_c_s is None or not math.isfinite(event.tau_c_s) or event.tau_c_s <= 0.0:
            speed = abs(float(event.v_impact_m_s))
            if speed > 0.0:
                event.tau_c_s = hertz_duration(
                    eff_mass, obs.reduced_contact_radius_m or radius,
                    reduced_modulus(moving, surface), speed,
                )
            else:
                event.tau_c_s = 0.0
        valid_events.append(event)
    obs.events = valid_events


def _extract_scene(row, resources, duration_s, files, drv):
    if not isinstance(duration_s, (int, float)) or isinstance(duration_s, bool) or not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError(f"duration_s must be finite and positive, got {duration_s!r}")
    n_samples = max(1, int(round(float(duration_s) * SR)))

    canonical_root = Path(resources["canonical"])
    contacts_root = Path(resources["contacts"])
    ev_variant = str(row.get("evidence_variant") or row.get("variant") or "")
    ev_files = _find_evidence_files(canonical_root, row)
    gen_chs = compile_generic_channels(row, resources)
    ch_kinds = [k for k, _ in gen_chs]
    ch_mats_flat = " ".join(" ".join(ms) for _, ms in gen_chs).lower()

    t_d = np.asarray(drv["times"], dtype=np.float64)
    if t_d.ndim != 1 or len(t_d) == 0 or not np.all(np.isfinite(t_d)):
        raise ValueError("Driver 'times' must be a non-empty 1D array of finite timestamps")
    if len(t_d) > 1 and np.any(np.diff(t_d) < 0.0):
        raise ValueError("Driver 'times' must be monotonically non-decreasing")

    def _aligned_driver_channel(name: str, clip_hi: float | None = None) -> tuple[np.ndarray, bool]:
        if name not in drv.files:
            return np.zeros_like(t_d), False
        arr = np.asarray(drv[name], dtype=np.float64)
        if arr.shape != t_d.shape:
            raise ValueError(f"Driver channel {name!r} shape {arr.shape} does not match times {t_d.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Driver channel {name!r} contains non-finite values")
        out = np.maximum(arr, 0.0)
        if clip_hi is not None:
            out = np.minimum(out, clip_hi)
        return out, True

    pw_d, has_pw_meter = _aligned_driver_channel("power_w")
    ee_d, has_ee_meter = _aligned_driver_channel("event_energy_j")
    br_d, _ = _aligned_driver_channel("brightness", clip_hi=1.0)
    vid_sha = str(drv["video_sha256"].item()) if "video_sha256" in drv.files else str(row.get("video_sha256") or "")
    src_sha = str(drv["physical_source_sha256"].item()) if "physical_source_sha256" in drv.files else str(row.get("source_sha256") or "")
    drv_extra_meta: dict[str, Any] = {}
    for em_key in ("extra_meta_json", "extra_metadata_json"):
        if em_key in drv.files:
            try:
                parsed_em = json.loads(str(drv[em_key].item()))
                if isinstance(parsed_em, dict):
                    drv_extra_meta.update(parsed_em)
            except Exception:
                pass
    if isinstance(row.get("extra_meta"), dict):
        drv_extra_meta.update(row["extra_meta"])
    src_json_doc = _lookup_source_json_by_sha(canonical_root, src_sha)
    if "config_json" not in ev_files and isinstance(src_json_doc, dict) and src_json_doc.get("_resolved_path"):
        rp = Path(str(src_json_doc["_resolved_path"]))
        cand_cfgs = [
            rp.parent / f"{rp.stem.split('_')[0]}_config.json",
            rp.parent / "evidence" / f"{rp.stem}_config.json",
        ]
        for cc in cand_cfgs:
            if ev_variant and cc.name.split("_")[0] != ev_variant:
                continue
            if cc.is_file():
                ev_files["config_json"] = cc
                break

    drv_duration = float(drv["duration_s"].item()) if "duration_s" in drv else None
    def _finite_num(val) -> float | None:
        if not isinstance(val, bool) and isinstance(val, Real) and math.isfinite(val):
            return float(val)
        return None

    def _sidecar_times(z, n_len: int, default_fps: float, label: str) -> np.ndarray:
        if "times" in z.files:
            ts = np.asarray(z["times"], dtype=np.float64)
            if ts.ndim != 1 or len(ts) != n_len or not np.all(np.isfinite(ts)):
                raise ValueError(f"{label} sidecar 'times' must be 1D, finite, and match signal length")
            if n_len >= 2 and np.any(np.diff(ts) <= 0.0):
                raise ValueError(f"{label} sidecar 'times' must be strictly increasing")
            return ts
        fps = float(_sidecar_metadata(z).get("fps", default_fps))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid {label} capture cadence")
        return np.arange(n_len, dtype=np.float64) / fps

    first_row = drv["first_row"].item() if "first_row" in drv else row.get("first_row")
    if first_row is None and ev_files.get("recording_window"):
        window = json.loads(ev_files["recording_window"].read_text(encoding="utf8"))
        if vid_sha and vid_sha == window.get("video_sha256") and src_sha in {
                window.get("source_sha256"), window.get("trace_sha256"), window.get("selected_state_sha256")}:
            first_row = window.get("first_row", first_row)
    def matches(path, field):
        with np.load(path, allow_pickle=True) as side:
            signal = "signed_velocity" if field == "joint_npz_path" else "support_load_n"
            if signal not in side:
                return False
            meta = _sidecar_metadata(side)
            if not isinstance(meta.get("description", {}), dict):
                return False
            if not isinstance(meta.get("description", {}).get("geometry", {}), dict):
                return False
            if "fps" in meta:
                meta["fps"] = float(meta["fps"])
                if not math.isfinite(meta["fps"]) or meta["fps"] <= 0.:
                    return False
            required = [signal] if signal=="signed_velocity" else [signal, "slip_speed_m_s"]
            optional = ("signed_slip_velocity_m_s", "traversal_speed_m_s", "rotational_surface_speed_m_s",
                        "joint_position_m", "joint_position", "recorded_torque_nm", "torque_nm",
                        "angular_speed_rad_s")
            channels = required + [k for k in side.files if k in optional or k.endswith("_load_n")
                                   or k == "clamp_force_n"]
            size = len(side[signal])
            for name in set(channels):
                data = np.asarray(side[name], dtype=float)
                if data.shape != (size,) or not np.isfinite(data).all():
                    return False
            if signal=="signed_velocity":
                if meta.get("unit","m/s") not in {"rad/s", "m/s"}:
                    return False
                if meta.get("radius_m") is not None and (
                        not isinstance(meta["radius_m"], Real) or not math.isfinite(meta["radius_m"]) or meta["radius_m"] <= 0):
                    return False
            default_fps = 30. if signal=="signed_velocity" else 60.
            times = _sidecar_times(side, size, default_fps, signal)
            if "times" not in side:
                meta.setdefault("fps", default_fps)
            duration = drv_duration or row.get("duration_s")
            return _matching_window(meta, times, duration, vid_sha, src_sha, first_row,
                                    timestamped="times" in side, render_duration=duration_s)
    contact_npz_path, joint_npz_path = _resolve_sidecar_paths(contacts_root, row, matches)

    # Purely physical fallback if `gen_chs` is empty on an unseen custom scene
    if not ch_kinds and joint_npz_path.is_file():
        ch_kinds = ["joint"]

    contact_kd: float | None = None
    contact_mu: float = 0.35
    mass_kg: float = 0.10
    target_mass_kg: float = 0.065
    source_density_kg_m3 = None
    spec_radius_m: float | None = None
    support_length_m: float = 0.350
    curved_arc_m: float | None = None
    table_length_m: float = 1.000
    vessel_r_m: float = 0.036
    vessel_h_m: float = 0.120
    vessel_floor_h_m: float = 0.003
    box_dims_m: tuple[float, float, float] = (0.18, 0.14, 0.10)
    specimen_dims = support_dims = table_dims = None
    table_material = ""
    mount_damping_ns_m = None
    lid_thickness = 0.0045
    is_open_vessel = False
    has_curved_usda_ramp = False
    scene_keys: set[str] = set()
    cfg_doc: dict[str, Any] = {}
    bodies = {}
    hints = row.get("material_hints") or {}

    def read_contact_materials(entries_dict):
        nonlocal contact_kd, contact_mu, mount_damping_ns_m
        if not isinstance(entries_dict, dict):
            return
        for key, props in sorted(entries_dict.items()):
            if not isinstance(props, dict):
                continue
            kd, mu = _finite_num(props.get("kd")), _finite_num(props.get("mu"))
            if "mount" in key.lower():
                if kd is not None:
                    mount_damping_ns_m = kd
            elif "support" in key.lower() and not bodies:
                if kd is not None:
                    contact_kd = kd
                if mu is not None:
                    contact_mu = mu

    config_path = ev_files.get("config_json")
    if config_path:
        cfg_doc = config_document(config_path)
    root = resources.get("asset_root")
    if root is None:
        root = _default_asset_root(canonical_root)
    sc = {}
    for path in (config_path, ev_files.get("scene_template_config")):
        if path:
            sc = (cfg_doc if path == config_path else config_document(path)).get("scene") or {}
            scene_keys.update(sc)
            bodies = scene_bodies(sc, path.parent, root, archived_assets(resources.get("physics_ground_truth")))
            if bodies:
                break
    if bodies:
        has_curved_usda_ramp = bool(bodies.get("support", {}).get("track_dims_m"))
        sp_spec = sc.get("specimen", {}).get("spawn", {}) if isinstance(sc.get("specimen"), dict) else {}
        if isinstance(sp_spec, dict):
            if isinstance(sp_spec.get("size"), list) and len(sp_spec["size"]) == 3:
                specimen_dims = tuple(map(float, sp_spec["size"]))
            mp = sp_spec.get("mass_props", {})
            if isinstance(mp, dict) and _finite_num(mp.get("mass")) is not None:
                mass_kg = float(mp["mass"])
            if _finite_num(sp_spec.get("radius")) is not None:
                spec_radius_m = float(sp_spec["radius"])
        sp_supp = sc.get("support", {}).get("spawn", {}) if isinstance(sc.get("support"), dict) else {}
        if isinstance(sp_supp, dict):
            if isinstance(sp_supp.get("size"), list) and len(sp_supp["size"]) >= 2:
                support_length_m = float(max(sp_supp["size"][:2]))
                if len(sp_supp["size"]) >= 3:
                    support_dims = tuple(map(float, sp_supp["size"][:3]))
                    box_dims_m = support_dims
            elif isinstance(sp_supp.get("usd_path"), str):
                arc_m = _extract_usda_span_m(Path(sp_supp["usd_path"]))
                if arc_m is not None:
                    curved_arc_m = arc_m
                    support_length_m = arc_m
                    has_curved_usda_ramp = True
        sp_tab = sc.get("table", {}).get("spawn", {}) if isinstance(sc.get("table"), dict) else {}
        if isinstance(sp_tab, dict) and isinstance(sp_tab.get("size"), list) and len(sp_tab["size"]) >= 2:
            table_length_m = float(max(sp_tab["size"][:2]))
            if len(sp_tab["size"]) == 3:
                table_dims = tuple(map(float, sp_tab["size"]))
        sp_brd = sc.get("board", {}).get("spawn", {}) if isinstance(sc.get("board"), dict) else {}
        if isinstance(sp_brd, dict) and isinstance(sp_brd.get("size"), list) and len(sp_brd["size"]) >= 2:
            support_length_m = float(max(sp_brd["size"][:2]))

        specimen = bodies.get("specimen", {})
        support = bodies.get("support", {})
        specimen_dims = specimen.get("dims_m") or specimen_dims
        support_dims = support.get("dims_m") or support_dims
        mass_kg = specimen.get("mass_kg", mass_kg)
        if support_dims and curved_arc_m is None:
            support_length_m = max(support_dims[:2])

    sdoc = {}
    proto = {}
    if "protocol_json" in ev_files:
        record = json.loads(ev_files["protocol_json"].read_text(encoding="utf8"))
        proto = record.get("protocol", record)
    if "spec_json" in ev_files:
        sdoc = json.loads(ev_files["spec_json"].read_text(encoding="utf-8"))
        mount = sdoc.get("mount", {})
        if isinstance(mount, dict) and _finite_num(mount.get("damping_ns_m")) is not None:
            mount_damping_ns_m = float(mount["damping_ns_m"])
        table_spec = sdoc.get("table")
        if isinstance(table_spec, dict) and isinstance(table_spec.get("material"), str):
            table_material = tabletop_material_name(table_spec["material"])
        if isinstance(sdoc.get("specimen"), dict) and _finite_num(sdoc["specimen"].get("mass_kg")) is not None:
            mass_kg = float(sdoc["specimen"]["mass_kg"])
        if isinstance(sdoc.get("support"), dict) and _finite_num(sdoc["support"].get("mass_kg")) is not None:
            target_mass_kg = float(sdoc["support"]["mass_kg"])

    if "variant_json" in ev_files:
        vj = json.loads(ev_files["variant_json"].read_text(encoding="utf-8"))
        v_proto = vj.get("protocol") if isinstance(vj, dict) else None
        visual = vj.get("visual_geometry") if isinstance(vj, dict) else None
        blade = visual.get("blade_size_m") if isinstance(visual, dict) else None
        if ("specimen" in bodies and isinstance(blade, list) and len(blade) == 3
                and all(_finite_num(x) is not None and x > 0 for x in blade)):
            bodies["specimen"]["blade_dims_m"] = tuple(blade)
        if isinstance(v_proto, dict):
            base_proto = dict(proto) if isinstance(proto, dict) else {}
            merged_cm = _deep_merge_contact_materials(base_proto.get("contact_materials"), v_proto.get("contact_materials"))
            proto = {**base_proto, **v_proto}
            if merged_cm:
                proto["contact_materials"] = merged_cm
    if isinstance(proto, dict):
        if _finite_num(proto.get("source_density_kg_m3")) is not None and float(proto["source_density_kg_m3"]) > 0:
            source_density_kg_m3 = float(proto["source_density_kg_m3"])
        if isinstance(proto.get("box_size_m"), list) and len(proto["box_size_m"]) == 3:
            box_dims_m = tuple(map(float, proto["box_size_m"]))
        if proto.get("lid_thickness_m"):
            lid_thickness = float(proto["lid_thickness_m"])
        fc_desc = str(proto.get("floor_collider", ""))
        cm_desc = str(proto.get("contact_meter", ""))
        if "cup" in cm_desc.lower() or "rim" in fc_desc.lower():
            is_open_vessel = True
            m_col = _MM_COLLIDER_RE.search(fc_desc)
            if m_col:
                vessel_r_m = float(m_col.group(1)) * 0.001
                vessel_floor_h_m = float(m_col.group(2)) * 0.001

    entries = _deep_merge_contact_materials(
        proto.get("contact_materials") if isinstance(proto, dict) else None,
        cfg_doc.get("contact_materials") if isinstance(cfg_doc, dict) else None,
    )
    read_contact_materials(entries)

    # =========================================================================
    geometry = {}
    if all(isinstance(sdoc.get(key), dict) and sdoc[key].get("role")
           for key in ("specimen", "support")):
        geometry = rigid_fields(sdoc, ev_variant, proto, bodies)
        if geometry["support_boundary_b"] == "rail_supported":
            checkout = resources.get("asset_root")
            if checkout is None:
                source = ev_files.get("states_npz", canonical_root)
                checkout = next((p for p in source.parents if (p / "assets" / "models").is_dir()), None)
            if checkout is None:
                checkout = _default_asset_root(canonical_root)
            geometry.update(rail_fixture_fields(geometry, bodies, checkout, ev_files.get("fixture_usd")))
        mass_kg = geometry.get("mass_kg", mass_kg)
        if geometry["target_mass_kg"] is not None:
            target_mass_kg = geometry["target_mass_kg"]
        is_open_vessel |= geometry["secondary_shape"] == "open_cyl_vessel"
        contact_mu = geometry["contact_mu"]
        if "contact_kd" in geometry:
            contact_kd = geometry["contact_kd"]

    has_body_geometry = any(geometry.get(key) for key in
                            ("primary_dims_m", "secondary_dims_m", "primary_shape", "secondary_shape"))
    if not has_body_geometry:
        physical = contact_parameters(entries, contact_pair_names(bodies), bodies)
        contact_mu = physical.get("contact_mu", contact_mu)
        contact_kd = physical.get("contact_kd", contact_kd)
        primary, secondary = (bodies.get(name, {}) for name in contact_pair_names(bodies))
        mass_kg = primary.get("mass_kg", mass_kg)
        target_mass_kg = secondary.get("mass_kg", target_mass_kg)
    elif contact_kd is None and entries:
        # Preserve authored support contact_kd even when BOTH scene bodies and physical_spec are present.
        physical = contact_parameters(entries, contact_pair_names(bodies), bodies)
        if physical.get("contact_kd") is not None:
            contact_kd = physical["contact_kd"]
        elif not bodies:
            for key, props in sorted(entries.items()):
                if isinstance(props, dict) and "support" in key.lower() and "mount" not in key.lower():
                    kd_c = _finite_num(props.get("kd"))
                    if kd_c is not None:
                        contact_kd = kd_c
                        break
        if contact_kd is not None:
            geometry["contact_kd"] = contact_kd

    # Protocol-level contact_kd fallback when contact_materials selectors supplied none
    # (never import Isaac's global scene-config solver default `cfg_doc["contact_kd"]` as an audio pair dashpot).
    if contact_kd is None and isinstance(proto, dict):
        top_kd = _finite_num(proto.get("contact_kd"))
        if top_kd is not None:
            contact_kd = top_kd
            if geometry:
                geometry.setdefault("contact_kd", contact_kd)

    # Strictly causal deterministic seed derived only from immutable physical setup (zero duration/telemetry dependence).
    seed = _deterministic_physical_seed((
        tuple(sorted(set(gen_chs))),
        round(float(mass_kg or 0.0), 5),
        round(float(contact_mu), 4),
        round(float(contact_kd), 2) if contact_kd is not None else None,
        tuple(sorted(scene_keys)),
    ))

    def _finalize_joint_observation(obs: CausalSceneObservation) -> CausalSceneObservation:
        if obs.mechanism_kind == "joint_lugre_and_seal" and obs.joint_submode == "cork_bottle":
            gauge = obs.vessel_floor_thickness_m
            for data in (src_json_doc, proto, cfg_doc, drv_extra_meta, row):
                if isinstance(data, dict):
                    vessel = data.get("bottle_geometry") or data.get("vessel_geometry") or data
                    if isinstance(vessel, dict):
                        measured_gauge = _finite_num(vessel.get("wall_thickness_m"))
                        if measured_gauge and measured_gauge > 0:
                            gauge = measured_gauge
                    for prop in ("neck_radius_m", "neck_length_m", "cavity_volume_m3", "vessel_height_m"):
                        value = vessel.get(prop) if isinstance(vessel, dict) else None
                        val_f = _finite_num(value)
                        if val_f is not None and val_f > 0.0:
                            setattr(obs, prop, val_f)
            # Cylindrical cavity equivalent, with the glass gauge supplied by
            # vessel evidence (the floor gauge is the fallback shell gauge).
            h = obs.vessel_height_m
            r = math.sqrt(obs.cavity_volume_m3/(math.pi*h))
            diameter = 2*(r+gauge)
            obs.vessel_radius_m = r
            obs.support_dims_m = (h, diameter, gauge)
            obs.target_mass_kg = resolve_si_material("glass").density_kg_m3*(
                math.pi*(r+gauge)**2*(h+gauge)-obs.cavity_volume_m3)
            obs.joint_radius_m = obs.neck_radius_m
        if (obs.mechanism_kind == "joint_lugre_and_seal" and not len(obs.slip_speed_48k)
                and len(obs.power_w_48k) and obs.joint_submode not in {"cantilever_pluck", "tape_measure", "screw_thread", "spring_latch"}):
            # Without a measured reaction/speed pair, take gravitational
            # preload as the normal force and infer slip from metered work.
            obs.load_n_48k = np.where(obs.power_w_48k > 0.0, obs.mass_kg * 9.81, 0.0)
            traction = obs.contact_mu * obs.load_n_48k
            obs.slip_speed_48k = np.divide(obs.power_w_48k, traction, out=np.zeros_like(traction), where=traction > 0.0)
        return obs

    def observation(*args, **fields):
        fields.setdefault("contact_mu", contact_mu)
        fields.setdefault("contact_kd", contact_kd)
        fields.update(geometry)
        if has_body_geometry:
            fields["mount_damping_override"] = mount_damping_ns_m
            if not fields.get("support_table_material") and not fields.get("separate_slide_surface"):
                fields["support_table_material"] = table_material
            if fields.get("secondary_shape") == "fixed_wall" and fields.get("support_table_material"):
                fields["slide_surface_material"] = fields["support_table_material"]
            obs = CausalSceneObservation(*args, **fields, scene_bodies=bodies, contact_materials=entries)
            return _finalize_joint_observation(obs)
        obs = CausalSceneObservation(*args, **fields)
        apply_scene_geometry(obs, bodies, entries, hints)
        if obs.contact_kd is None and contact_kd is not None:
            obs.contact_kd = contact_kd
        if curved_arc_m is not None:
            obs.support_length_m = curved_arc_m
        return _finalize_joint_observation(obs)

    # BRANCH A: Scenes with rich `contact-evidence/*.npz` 3D kinematics
    # =========================================================================
    if contact_npz_path.is_file():
        cz = files.enter_context(np.load(contact_npz_path, allow_pickle=True))
        if "support_load_n" in cz.files and "slip_speed_m_s" in cz.files:
            load = np.maximum(np.nan_to_num(np.asarray(cz["support_load_n"], dtype=np.float64), nan=0.0), 0.0)
            raw_slip = np.nan_to_num(np.asarray(cz["slip_speed_m_s"], dtype=np.float64))
            slip_v = np.abs(raw_slip)
            if len(load) == 0 or len(slip_v) != len(load):
                raise ValueError(f"Invalid contact sidecar lengths: load={len(load)}, slip={len(slip_v)}")
            t_c = _sidecar_times(cz, len(load), 60.0, "Contact")
            contact_meta = _sidecar_metadata(cz)
            desc = contact_meta.get("description", {})
            curved_radius = desc.get("geometry", {}).get("bowl_radius")
            if "table_peak_load_n" in cz:
                load = np.maximum(0., np.asarray(cz["table_peak_load_n"], dtype=float))
            rot_v = (
                np.maximum(np.nan_to_num(np.asarray(cz["rotational_surface_speed_m_s"], dtype=np.float64), nan=0.0), 0.0)
                if "rotational_surface_speed_m_s" in cz.files and len(cz["rotational_surface_speed_m_s"]) == len(load)
                else np.zeros_like(load)
            )
            trav_v = (
                np.maximum(np.nan_to_num(np.asarray(cz["traversal_speed_m_s"], dtype=np.float64), nan=0.0), 0.0)
                if "traversal_speed_m_s" in cz.files and len(cz["traversal_speed_m_s"]) == len(load)
                else np.zeros_like(load)
            )
            has_bstate = False
            b_state = None
            vx = vy = vz = np.zeros_like(load)
            vxy = trav_v.copy()
            if "body_state" in cz.files:
                cand_bs = np.asarray(cz["body_state"], dtype=np.float64)
                if cand_bs.ndim == 2 and cand_bs.shape[0] == len(load) and cand_bs.shape[1] >= 10:
                    has_bstate = True
                    b_state = cand_bs
                    vx, vy, vz = b_state[:, 7], b_state[:, 8], b_state[:, 9]
                    vxy = np.hypot(vx, vy)
            ang_w = (
                np.maximum(np.nan_to_num(np.asarray(cz["angular_speed_rad_s"], dtype=np.float64), nan=0.0), 0.0)
                if "angular_speed_rad_s" in cz.files and len(cz["angular_speed_rad_s"]) == len(load)
                else np.zeros_like(load)
            )
            gap_arr = (
                np.asarray(cz["contact_gap_m"], dtype=np.float64)
                if "contact_gap_m" in cz.files and len(cz["contact_gap_m"]) == len(load)
                else None
            )

            # In-window mask so post-window telemetry never alters silence or classification.
            in_win_c = (t_c >= 0.0) & (t_c < duration_s)
            spin_active_c = np.zeros(len(load), dtype=bool)
            torsional_face = np.zeros(len(load), dtype=bool)
            axial_rot_v = np.zeros_like(load)
            face_point = desc.get("geometry", {}).get("local_point")
            centered_face = isinstance(face_point, list) and face_point[:2] == [0., 0.]
            if "slide" in ch_kinds and ("wood" in ch_mats_flat or centered_face):
                # Strictly causal running torsional-vs-translational comparison (never peeks at future frames!).
                axial = np.abs(b_state[:, 12]) if (has_bstate and b_state.shape[1] >= 13) else ang_w
                arm = min(specimen_dims[:2]) / 2.0 if specimen_dims else (spec_radius_m or 0.03)
                axial_rot_v = axial * arm
                w_m = in_win_c & (load > 0.02)
                cum_rot = np.cumsum(np.where(w_m, axial_rot_v * load, 0.0))
                cum_lin = np.cumsum(np.where(w_m, np.maximum(trav_v, vxy) * load, 0.0))
                torsional_face = in_win_c & (cum_rot > cum_lin)
                spin_active_c = torsional_face & (axial_rot_v > 0.002)
            spin_contact = bool(np.any(spin_active_c))

            # A.1: Heavy precessing metal disc (immutable channel/scene identity only; never scan future angular speed!)
            is_disc_spin = ("disc rim" in ch_mats_flat) or ("disc" in scene_keys)
            if is_disc_spin:
                r_disc = spec_radius_m if (spec_radius_m and spec_radius_m > 0) else 0.038
                in_c = in_win_c & (load > 0.05)
                drv_disc_evs = [
                    DiscreteStrikeEvent(time_s=float(t_d[i]), energy_j=float(ee_d[i]), event_role="primary")
                    for i in np.flatnonzero(ee_d > 1.0e-8)
                    if 0.0 <= float(t_d[i]) < duration_s
                ]
                has_disc_pw = bool(np.any(pw_d[(t_d >= 0.0) & (t_d < duration_s)] > 1.0e-8))
                nz_c = np.flatnonzero(in_c)
                if len(nz_c) == 0 and not drv_disc_evs and not has_disc_pw:
                    return observation(
                        mechanism_kind="heavy_disc_precession",
                        duration_s=duration_s,
                        n_samples=n_samples,
                        seed=seed,
                        verified_non_contact=True,
                    )
                events: list[DiscreteStrikeEvent] = list(drv_disc_evs)
                last_t_ev = -1.0
                seen_disc_contact = False
                for k in range(len(t_c)):
                    tk = float(t_c[k])
                    if tk < 0.0 or tk >= duration_s:
                        continue
                    if not in_c[k]:
                        continue
                    first_touch = (not seen_disc_contact) and load[k] > 0.4
                    seen_disc_contact = True
                    if k == 0:
                        continue
                    dv_z = float(vz[k] - vz[k - 1])
                    approaching = float(vz[k - 1]) < -0.02 and dv_z > 0.055
                    if first_touch or (approaching and (tk - last_t_ev) > max(0.038, 0.45 / max(float(ang_w[k]), 2.0))):
                        if not any(abs(e.time_s - tk) < 0.03 for e in drv_disc_evs):
                            v_eff = max(abs(dv_z), abs(float(vz[k - 1])))
                            e_rim = 0.35 * 0.5 * mass_kg * (v_eff ** 2)
                            if e_rim > 1.0e-9:
                                events.append(
                                    DiscreteStrikeEvent(
                                        time_s=tk,
                                        energy_j=e_rim,
                                        v_impact_m_s=v_eff,
                                        event_role="primary",
                                    )
                                )
                                last_t_ev = tk

                deb_ld, _ = causal_debounce_sliding_load(
                    t_c, load, np.maximum(rot_v, 0.01 * (ang_w > 1.5)), gap_arr, hold_tau_s=0.08
                )
                act_disc_48k = _causal_hold_to_48k(t_c, (deb_ld > 0.02).astype(np.float64), n_samples) > 0.5
                load_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, deb_ld, n_samples), 0.006)
                trav_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, np.maximum(rot_v, 0.012 * ang_w * r_disc), n_samples), 0.006)
                ang_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, ang_w, n_samples), 0.010)
                load_48k[~act_disc_48k] = 0.0
                trav_48k[~act_disc_48k] = 0.0
                ang_48k[~act_disc_48k] = 0.0
                disc_pw_48k = _causal_hold_to_48k(t_d, pw_d, n_samples) if has_pw_meter else np.zeros(0, dtype=np.float64)
                return observation(
                    mechanism_kind="heavy_disc_precession",
                    duration_s=duration_s,
                    n_samples=n_samples,
                    seed=seed,
                    primary_material="copper_spring",
                    secondary_material="hardwood",
                    mass_kg=mass_kg,
                    rolling_radius_m=r_disc,
                    disc_thickness_m=float(
                        proto.get("disc_thickness_m")
                        or cfg_doc.get("scene", {}).get("specimen", {}).get("spawn", {}).get("height", 0.006)
                    ),
                    load_n_48k=load_48k,
                    travel_speed_48k=trav_48k,
                    angular_speed_48k=ang_48k,
                    power_w_48k=disc_pw_48k,
                    events=events,
                    provenance_note="disc_precession_rim_contact",
                )

            # A.2: Curved Track / Ramp / Ridge / Cylinder / Bowl Roll
            loaded_win = in_win_c & (load > 0.02)
            is_rolling = ("roll" in ch_kinds) or ("slide" not in ch_kinds and not spin_contact and bool(np.any(loaded_win)) and (
                float(np.percentile(rot_v[loaded_win], 75)) > 1.2 * float(np.percentile(slip_v[loaded_win], 75))
            ))
            # Collect any discrete driver collision events (`ramp_target`, `ridge_roll`)
            drv_roll_events: list[DiscreteStrikeEvent] = [
                DiscreteStrikeEvent(
                    time_s=float(t_d[i]),
                    energy_j=float(ee_d[i]),
                    event_role="target_hit",
                )
                for i in np.flatnonzero(ee_d > 1.0e-8)
                if 0.0 <= float(t_d[i]) < duration_s
            ]

            if has_curved_usda_ramp and "target" not in scene_keys:
                if spec_radius_m is not None and spec_radius_m > 0:
                    r_ball = spec_radius_m
                elif bodies.get("specimen", {}).get("primitive_radius_m"):
                    r_ball = float(bodies["specimen"]["primitive_radius_m"])
                elif specimen_dims:
                    r_ball = min(specimen_dims) / 2.0
                else:
                    # Causal fallback: first qualifying rotational observation rather than clip-wide median.
                    sp_idx = np.flatnonzero(in_win_c & (ang_w > 2.0))
                    r_ball = float(rot_v[sp_idx[0]] / ang_w[sp_idx[0]]) if len(sp_idx) else 0.030
                r_ball = float(np.clip(r_ball, 0.012, 0.080))

                in_contact = np.zeros(len(t_c), dtype=bool)
                eff_load = np.zeros(len(t_c), dtype=np.float64)
                eff_roll_v = np.zeros(len(t_c), dtype=np.float64)
                eff_slip_v = np.zeros(len(t_c), dtype=np.float64)
                events = list(drv_roll_events)
                last_ev_t = -1.0
                seen_ramp_contact = False

                for k in range(len(t_c)):
                    tk = float(t_c[k])
                    if tk < 0.0 or tk >= duration_s:
                        continue
                    on_ramp = load[k] > 0.02
                    on_receiver_table = (
                        seen_ramp_contact
                        and (not on_ramp)
                        and has_bstate
                        and abs(float(vz[k])) < 0.14
                        and max(float(rot_v[k]), float(vxy[k])) > 0.025
                        and float(b_state[k, 2]) < 2.2 * r_ball
                    )
                    prev_seen = seen_ramp_contact
                    if on_ramp:
                        seen_ramp_contact = True
                        in_contact[k] = True
                        eff_load[k] = float(load[k])
                        eff_roll_v[k] = max(float(rot_v[k]), float(trav_v[k]))
                        eff_slip_v[k] = float(slip_v[k])
                    elif on_receiver_table:
                        in_contact[k] = True
                        eff_load[k] = mass_kg * 9.81
                        eff_roll_v[k] = max(float(rot_v[k]), float(vxy[k]))
                        eff_slip_v[k] = abs(float(vxy[k]) - float(rot_v[k])) * 0.25

                    # Reconcile measured and inferred contacts locally in time (do NOT let a later target hit delete an earlier landing).
                    if k >= 1 and not any(0 <= tk-e.time_s < 0.08 for e in drv_roll_events):
                        if (not prev_seen) and load[k] > 0.50 and float(vz[k - 1]) < -0.02:
                            v_n = abs(float(vz[k - 1]))
                            e_hit = 0.5 * mass_kg * (v_n ** 2)
                            events.append(DiscreteStrikeEvent(time_s=tk, energy_j=e_hit, v_impact_m_s=v_n))
                            last_ev_t = tk
                        elif prev_seen and not on_ramp and has_bstate and vz[k-1] < 0 <= vz[k]:
                            # A bouncing ball can leave the receiver within a single frame.
                            # Bound its height by the possible outbound flight in that frame.
                            dt = tk-t_c[k-1]
                            if min(b_state[k-1, 2], b_state[k, 2]) <= r_ball + dt*max(-vz[k-1], vz[k]) and tk > last_ev_t:
                                speed_n = float(-vz[k-1])
                                events.append(DiscreteStrikeEvent(tk, .5*mass_kg*speed_n**2,
                                                                  speed_n, event_role="landing"))
                                last_ev_t = tk

                nz_c = np.flatnonzero(in_contact)
                has_ct_pw = bool(np.any(pw_d[(t_d >= 0.0) & (t_d < duration_s)] > 1.0e-8))
                if len(nz_c) == 0 and not events and not has_ct_pw:
                    return observation(mechanism_kind="curved_track_roll", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)

                act_ct_48k = _causal_hold_to_48k(t_c, in_contact.astype(np.float64), n_samples) > 0.5
                load_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, eff_load, n_samples), 0.005)
                trav_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, eff_roll_v, n_samples), 0.005)
                slip_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, eff_slip_v, n_samples), 0.005)
                load_48k[~act_ct_48k] = 0.0
                trav_48k[~act_ct_48k] = 0.0
                slip_48k[~act_ct_48k] = 0.0
                ct_pw_48k = _causal_hold_to_48k(t_d, pw_d, n_samples) if has_pw_meter else np.zeros(0, dtype=np.float64)
                p_mat_r = "wood_medium" if "wood" in ch_mats_flat else "steel"
                sec_mat = hints.get("receiver") or "rigid_chute"
                return observation(
                    mechanism_kind="curved_track_roll",
                    duration_s=duration_s,
                    n_samples=n_samples,
                    seed=seed,
                    primary_material=p_mat_r,
                    secondary_material=sec_mat,
                    mass_kg=mass_kg,
                    support_length_m=support_length_m,
                    rolling_radius_m=r_ball,
                    contact_kd=contact_kd,
                    contact_mu=contact_mu,
                    load_n_48k=load_48k,
                    travel_speed_48k=trav_48k,
                    slip_speed_48k=slip_48k,
                    power_w_48k=ct_pw_48k,
                    events=events,
                    provenance_note=f"contact_evidence_Lsupp_{support_length_m:.2f}m",
                )

            # A.3: Planar / Ramp-Target / Ridge / Cylinder / Bowl Rolling
            if is_rolling:
                r_ball = spec_radius_m if (spec_radius_m and spec_radius_m > 0) else 0.035
                roll_spd = np.maximum(rot_v, np.maximum(trav_v, vxy * (ang_w > 0.5)))
                deb_load, bridged = causal_debounce_sliding_load(t_c, load, roll_spd, gap_arr, gap_tol_m=0.0018, liftoff_gap_m=0.0025, hold_tau_s=0.14)
                active_m = in_win_c & (deb_load > 0.03) & ((roll_spd > 0.004) | (slip_v > 0.004))
                loaded_any = in_win_c & (deb_load > 0.03)
                events = list(drv_roll_events)
                if np.any(loaded_any):
                    first_idx = int(np.flatnonzero(loaded_any)[0])
                    if (first_idx >= 1 and not bridged[first_idx] and has_bstate
                            and float(vz[first_idx - 1]) < -0.05):
                        t0 = float(t_c[first_idx])
                        if not any(abs(e.time_s - t0) < 0.05 for e in drv_roll_events):
                            vn0 = abs(float(vz[first_idx - 1]))
                            events.append(DiscreteStrikeEvent(time_s=t0, energy_j=max(0.5 * mass_kg * vn0 * vn0, 5e-5), v_impact_m_s=vn0))
                has_roll_pw = bool(np.any(pw_d[(t_d >= 0.0) & (t_d < duration_s)] > 1.0e-8))
                if not np.any(active_m) and not events and not has_roll_pw:
                    return observation(mechanism_kind="solid_sphere_roll_collide", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)

                # Smooth heavy cylinder normal-load spikes so middle roll stays clean & grounded
                is_metal_roll = ("metal" in ch_mats_flat) or ("steel" in ch_mats_flat)
                clean_load = deb_load
                clean_slip = slip_v
                load_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, clean_load * active_m, n_samples), 0.008)
                trav_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, roll_spd * active_m, n_samples), 0.008)
                slip_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, clean_slip * active_m, n_samples), 0.008)
                active_roll = _causal_hold_to_48k(t_c, active_m.astype(float), n_samples) > 0.5
                for stream in (load_48k, trav_48k, slip_48k):
                    stream[~active_roll] = 0.0
                rolling_power = np.empty(0)
                meter = json.loads(str(drv["events_json"].item())) if "events_json" in drv.files else {}
                if has_pw_meter and meter.get("power_source") != "none" and (
                    meter.get("power_source") is not None or np.any(pw_d > 0.0)
                ):
                    raw_pw_48k = _causal_hold_to_48k(t_d, pw_d, n_samples)
                    # A sphere retains a single Hertz patch on the supporting
                    # plane. Profiled rollers can exchange contact features.
                    sphere = bodies.get("specimen", {}).get("shape") == "solid_sphere" or desc.get("geometry", {}).get("radius")
                    if sphere and gap_arr is not None and desc.get("sliding_work_proxy"):
                        rolling_power = _release_contact_work(raw_pw_48k, active_roll, .14)
                    else:
                        rolling_power = raw_pw_48k * active_roll
                p_mat_s = "steel" if is_metal_roll else "wood_medium"
                rolling_fields = {"bowl_curvature_m": curved_radius}
                spawn = cfg_doc.get("scene", {}).get("specimen", {}).get("spawn", {})
                if spawn.get("radius") and spawn.get("height"):
                    rolling_fields.update(primary_shape="solid_cylinder", primary_dims_m=(r_ball, spawn["height"], r_ball),
                                          primary_radius_m=r_ball)
                target = cfg_doc.get("scene", {}).get("target", {}).get("spawn", {})
                if target.get("size") and (target.get("mass_props") or {}).get("mass"):
                    # The rolling surface and the struck body are independent interfaces.
                    density = mass_kg / (4.0 * math.pi * (r_ball ** 3) / 3.0)
                    if abs(density / 2700.0 - 1.0) < 0.15:
                        p_mat_s = "aluminum"
                    rolling_fields = dict(
                        primary_shape="solid_sphere", primary_dims_m=(r_ball,) * 3,
                        secondary_shape="solid_block", secondary_dims_m=tuple(target["size"]),
                        target_mass_kg=target["mass_props"]["mass"], separate_slide_surface=True,
                        slide_dims_m=support_dims, slide_surface_material="hardwood",
                    )
                return observation(
                    **rolling_fields,
                    mechanism_kind="solid_sphere_roll_collide",
                    duration_s=duration_s,
                    n_samples=n_samples,
                    seed=seed,
                    primary_material=p_mat_s,
                    secondary_material="hardwood",
                    support_dims_m=support_dims,
                    table_dims_m=table_dims,
                    contact_mu=contact_mu,
                    contact_kd=contact_kd,
                    mass_kg=mass_kg,
                    rolling_radius_m=r_ball,
                    support_length_m=support_length_m,
                    load_n_48k=load_48k,
                    travel_speed_48k=trav_48k,
                    slip_speed_48k=slip_48k,
                    power_w_48k=rolling_power,
                    events=events,
                    provenance_note=f"gap_debounced_planar_roll_{p_mat_s}",
                )

            # A.4: Planar / Rail-Guided / Ridged / Seam / Abrasive / Foam / Brush / Blade Slide
            eff_slip = np.where(spin_active_c, np.maximum(slip_v, axial_rot_v), slip_v)
            signed_direction = np.ones_like(load)
            if has_bstate:
                # Orient arc length against the previous moving tangent. A right
                # angle continues the stroke; retracing the path reverses it.
                moving_rows = np.flatnonzero(in_win_c & (vxy > .0025))
                if len(moving_rows):
                    x, y = vx[moving_rows], vy[moving_rows]
                    reversal = x[1:]*x[:-1] + y[1:]*y[:-1] < 0.
                    directions = np.r_[1., np.cumprod(np.where(reversal, -1., 1.))]
                    signed_direction = _causal_zoh_at(t_c[moving_rows], directions, t_c)
                    signed_direction[signed_direction == 0.] = 1.
                if b_state.shape[1] >= 13:
                    signed_direction = np.where(spin_active_c, np.sign(b_state[:, 12]), signed_direction)
            if "signed_slip_velocity_m_s" in cz:
                measured_slip = np.asarray(cz["signed_slip_velocity_m_s"])
                signed_direction = np.sign(measured_slip)
                eff_slip = np.abs(measured_slip)
            else:
                signed_direction = np.where(raw_slip < 0., -1., signed_direction)
            motion_spd = eff_slip
            # A rotating face also slips through very slow reversals. Its
            # distributed slip measurement remains meaningful below the
            # translation threshold used to locate a travelling contact.
            speed_threshold = np.where(torsional_face, 0., .0025)
            deb_load, bridged = causal_debounce_sliding_load(
                t_c, load, motion_spd, gap_arr, gap_tol_m=0.0018, liftoff_gap_m=0.0020,
                hold_tau_s=0.220, motion_threshold=speed_threshold)
            rail_load = sum((np.maximum(cz[key], 0.) for key in cz.files
                             if ("rail" in key or "guide" in key) and key.endswith("_load_n")), np.zeros_like(load))
            active_s = in_win_c & ((deb_load > 0.06) | (rail_load > 0.)) & (motion_spd > speed_threshold)

            has_guide_rails = ("guide_left" in scene_keys) or ("guide_right" in scene_keys) or ("guide" in ch_mats_flat and "metal tool" not in ch_mats_flat)
            is_ridged = ("ridged" in ch_mats_flat) or ("ridges" in ch_mats_flat)
            is_seam = ("wood" in ch_mats_flat and "metal" in ch_mats_flat and len(gen_chs) >= 2 and not is_ridged)
            is_abrasive = ("stone" in ch_mats_flat) or ("abrasive" in ch_mats_flat)
            is_soft_wipe = ("foam" in ch_mats_flat) or ("soft_wipe" in ch_mats_flat)
            is_brush = "brush" in ch_mats_flat
            is_stylus = ("metal tool" in ch_mats_flat and not has_guide_rails) or ("stylus" in scene_keys)
            is_metal_blade = ("metal" in ch_mats_flat and "blade" in ch_mats_flat) or ("spatula" in scene_keys)

            events = []
            slide_sub = "wood_spin" if spin_contact else "planar"
            p_mat = "hardwood"
            s_mat = "wood_medium"

            if is_ridged:
                slide_sub = "ridged_scrape"
                p_mat = "aluminum"
                s_mat = "steel"
                # Strictly causal ridge impulse emission: emit each positive impulse packet
                # on its own timestamp without peeking at k+1 or fabricating a drop at clip end.
                ridge_channels = [key for key in cz.files if key.startswith("ridge") and key.endswith("_impulse_n_s")]
                if ridge_channels and mass_kg > 0.0:
                    impulse = sum(np.abs(np.nan_to_num(np.asarray(cz[key], dtype=np.float64), nan=0.0)) for key in ridge_channels)
                    for k in range(len(impulse)):
                        tk = float(t_c[k])
                        if tk < 0.0 or tk >= duration_s:
                            continue
                        jk = float(impulse[k])
                        if jk > 0.0:
                            events.append(DiscreteStrikeEvent(tk, (jk ** 2) / (2.0 * mass_kg), jk / mass_kg, event_role="ridge_tooth"))
                else:
                    # Causal ridge peak confirmation: confirm peak at k when power drops after k-1.
                    for k in range(2, len(t_d)):
                        tk = float(t_d[k])
                        if tk < 0.0 or tk >= duration_s:
                            continue
                        if pw_d[k - 1] > pw_d[k - 2] and pw_d[k - 1] >= pw_d[k]:
                            excess = pw_d[k - 1] - 0.5 * (pw_d[k - 2] + pw_d[k])
                            work = excess * 0.5 * max(float(t_d[k] - t_d[k - 2]), 0.0)
                            if work > 0.0:
                                events.append(DiscreteStrikeEvent(tk, float(work), event_role="ridge_tooth"))
            elif is_seam:
                slide_sub = "seam_cross"
                p_mat = "hardwood"
                s_mat = "aluminum"
                # Causal seam-crossing detector supporting bidirectional crossings across panel boundaries.
                seam_cross_times: list[float] = []
                seam_side_c: np.ndarray | None = None
                support = bodies.get("support", {})
                fraction = seam_fraction(support, cz, b_state[:, :3] if has_bstate else None)
                if fraction is not None:
                    seam_side_c = (fraction >= .5).astype(np.int8)
                    for k in range(1, len(t_c)):
                        tk = float(t_c[k])
                        if tk < 0.0 or tk >= duration_s or not active_s[k]:
                            continue
                        if seam_side_c[k] != seam_side_c[k - 1]:
                            seam_cross_times.append(tk)
                if not seam_cross_times and seam_side_c is None and np.any(active_s):
                    # Causal online perturbation detector over active sliding samples (no future lookahead).
                    seen_act = 0
                    dv_ema = 0.0
                    for k in range(1, len(t_c)):
                        tk = float(t_c[k])
                        if tk < 0.0 or tk >= duration_s or not active_s[k]:
                            continue
                        dv = abs(float(vz[k] - vz[k - 1])) + 0.5 * abs(float(vxy[k] - vxy[k - 1]))
                        seen_act += 1
                        if seen_act >= 6 and dv > max(3.5 * dv_ema, 0.03):
                            seam_cross_times.append(tk)
                            break
                        dv_ema = 0.85 * dv_ema + 0.15 * dv if seen_act > 1 else dv
                for t_sm in seam_cross_times:
                    if 0.0 <= t_sm < duration_s:
                        k = np.searchsorted(t_c, t_sm)
                        panels = seam_panels(support)
                        step = abs(panels[0][1][1,2]-panels[1][1][1,2]) if len(panels)==2 else 0.
                        # Work to lift the loaded leading edge is bounded by incident kinetic energy.
                        energy = min(.5*mass_kg*motion_spd[k]**2,
                                     deb_load[k]*step + .5*mass_kg*(vz[k]-vz[max(k-1,0)])**2)
                        if energy > 0:
                            events.append(DiscreteStrikeEvent(t_sm, energy, event_role="seam_tick"))
            elif is_abrasive:
                slide_sub = "abrasive"
                p_mat = "mineral_stone"
                s_mat = "hardwood"
            elif is_soft_wipe:
                slide_sub = "soft_wipe"
                p_mat = "soft_foam"
                s_mat = "porcelain"
            elif is_brush:
                slide_sub = "brush_sweep"
                p_mat = "brush_bristle"
                s_mat = "hardwood"
            elif is_stylus:
                slide_sub = "stylus"
                p_mat = "aluminum"
                s_mat = "hardwood"
            elif is_metal_blade:
                slide_sub = "spatula"
                p_mat = "aluminum"

            # Preserve independent driver strikes on slide scenes (unless already captured by ridge/seam events).
            for i in np.flatnonzero(ee_d > 1.0e-8):
                ti = float(t_d[i])
                if 0.0 <= ti < duration_s and not any(abs(e.time_s - ti) < 0.03 for e in events):
                    events.append(DiscreteStrikeEvent(time_s=ti, energy_j=float(ee_d[i]), event_role="primary"))

            if has_guide_rails and slide_sub in {"planar", "spatula", "stylus"}:
                if slide_sub == "planar":
                    s_mat = table_material or "wood_medium"
                last_clank = -1.0
                for k in range(1, len(t_c)):
                    tk = float(t_c[k])
                    if tk < 0.0 or tk >= duration_s or not active_s[k] or bridged[k]:
                        continue
                    dvx = float(vx[k] - vx[k - 1])
                    dvy = float(vy[k] - vy[k - 1])
                    # Project velocity change perpendicular to travel direction so pure axial rail acceleration does not clank.
                    spd_prev = math.hypot(float(vx[k - 1]), float(vy[k - 1]))
                    if spd_prev > 1.0e-4:
                        ux, uy = float(vx[k - 1]) / spd_prev, float(vy[k - 1]) / spd_prev
                        dv_lat = abs(-uy * dvx + ux * dvy)
                    else:
                        dv_lat = 0.0
                    d_ang = abs(float(ang_w[k] - ang_w[k - 1]))
                    if (dv_lat > 0.024 or (dv_lat > 0.014 and d_ang > 0.35)) and (tk - last_clank) > 0.28:
                        e_rail = 0.5 * mass_kg * dv_lat**2
                        events.append(
                            DiscreteStrikeEvent(
                                time_s=tk,
                                energy_j=e_rail,
                                v_impact_m_s=dv_lat,
                                event_role="rail_clank",
                            )
                        )
                        last_clank = tk

            has_slide_pw = bool(np.any(pw_d[(t_d >= 0.0) & (t_d < duration_s)] > 1.0e-8))
            if not np.any(active_s) and not events and not has_slide_pw:
                return observation(mechanism_kind="planar_guided_slide", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)

            # Strictly per-sample causal slip speed (never scanning future eff_slip samples!).
            load_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, deb_load * active_s, n_samples), 0.016)
            slip_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, eff_slip * active_s, n_samples), 0.016)
            direction = _causal_hold_to_48k(t_c, signed_direction, n_samples)
            slip_48k *= direction
            trav_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, trav_v * active_s, n_samples), 0.016)
            ang_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_c, ang_w * active_s, n_samples), 0.016) if spin_contact else np.zeros(0, dtype=np.float64)
            act_s_48k = _causal_hold_to_48k(t_c, active_s.astype(np.float64), n_samples) > 0.5
            load_48k[~act_s_48k] = 0.0
            slip_48k[~act_s_48k] = 0.0
            trav_48k[~act_s_48k] = 0.0
            if len(ang_48k):
                ang_48k[~act_s_48k] = 0.0
            if gap_arr is not None:
                lifted_48k = _causal_hold_to_48k(t_c, ((gap_arr > 0.0020) & (load <= 0.25)).astype(np.float64), n_samples) > 0.5
                load_48k[lifted_48k] = 0.0
                slip_48k[lifted_48k] = 0.0
                trav_48k[lifted_48k] = 0.0
                if len(ang_48k):
                    ang_48k[lifted_48k] = 0.0

            seam_state_48k = np.zeros(n_samples, dtype=np.int8)
            if slide_sub == "seam_cross":
                if seam_side_c is not None:
                    seam_state_48k = np.rint(
                        _causal_hold_to_48k(t_c, seam_side_c.astype(np.float64), n_samples)
                    ).astype(np.int8)
                else:
                    seam_ev = next((e for e in events if e.event_role == "seam_tick"), None)
                    if seam_ev is not None:
                        k_sm = min(n_samples, max(0, int(math.ceil(seam_ev.time_s * SR))))
                        seam_state_48k[k_sm:] = 1

            slide_pw_48k = _causal_hold_to_48k(t_d, pw_d, n_samples) if has_pw_meter else np.zeros(0, dtype=np.float64)

            # A penalty-force work proxy records the solver impulses on a face.
            # Average their work over the same persistence interval as the load.
            # Reset stored work on separation or a stop, so a new contact cannot
            # spend the previous contact's credit.
            if (has_pw_meter and slide_sub in {"planar", "wood_spin"} and not has_guide_rails
                    and gap_arr is not None and desc.get("sliding_work_proxy")):
                slide_pw_48k = _release_contact_work(slide_pw_48k, act_s_48k, .220)

            if has_pw_meter and (has_guide_rails or is_ridged or is_seam):
                # Independent driver impacts have their own energy meter.
                # Reconstructed lateral, ridge and seam impacts share the slide meter.
                separate = [e for e in events if e.event_role == "primary"]
                requests = [e for e in events if e.event_role != "primary"]
                slide_pw_48k, funded = _partition_contact_meter(slide_pw_48k, requests, .016)
                events = sorted(separate+funded, key=lambda e: e.time_s)

            return observation(
                mechanism_kind="planar_guided_slide",
                slide_submode=slide_sub,
                specimen_dims_m=specimen_dims,
                support_dims_m=support_dims,
                table_dims_m=table_dims,
                contact_kd=contact_kd,
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material=p_mat,
                secondary_material=s_mat,
                mass_kg=mass_kg,
                support_length_m=support_length_m,
                contact_mu=contact_mu,
                load_n_48k=load_48k,
                slip_speed_48k=slip_48k,
                travel_speed_48k=trav_48k,
                angular_speed_48k=ang_48k,
                power_w_48k=slide_pw_48k,
                initial_contact_load_n=float(load[0]) if t_c[0] == 0 and load[0] > 0 else None,
                seam_state_48k=seam_state_48k,
                seam_fraction_48k=(_causal_hold_to_48k(t_c, fraction, n_samples)
                                   if is_seam and fraction is not None else np.empty(0)),
                rail_load_n_48k=_causal_hold_to_48k(t_c, rail_load, n_samples)
                    if has_guide_rails else np.empty(0),
                events=events,
                provenance_note=f"gap_debounced_slide_{slide_sub}",
            )

    # Compute joint & deform/fracture eligibility BEFORE Branch B so empty `events_json="{}"`
    # or bare `impact` channels (e.g. ceramic press crush, empty bare basin) never hijack Branch C/F/G.
    is_mech_joint = (
        joint_npz_path.is_file()
        or ("joint" in ch_kinds)
        or ("hinge" in scene_keys)
        or ("plug" in scene_keys)
        or any(tok in ch_mats_flat for tok in ("retractable strip", "ratchet", "pawl", "spring steel", "steel beam", "cork", "screw", "thread", "mortise", "drawer", "hinge"))
    )
    is_deform_or_fracture = (
        ("deform" in ch_kinds)
        or ("fracture" in ch_kinds)
        or ("fabric" in ch_mats_flat)
        or ("woven" in ch_mats_flat and "elastic_rubber" not in ch_mats_flat)
        or ("knife" in scene_keys)
        or ("ceramic" in ch_mats_flat and "press" in ch_mats_flat)
    )

    # =========================================================================
    # BRANCH B: Causal Rigid Impact & Roll/Slide Scenes (`events_json` or bare rigid `impact`)
    # =========================================================================
    ev_doc: dict[str, Any] | None = None
    if "events_json" in drv.files:
        try:
            parsed_ev_doc = json.loads(str(drv["events_json"].item()))
            if isinstance(parsed_ev_doc, dict):
                ev_doc = parsed_ev_doc
        except Exception:
            ev_doc = {}
    has_authored_ev_doc = bool(ev_doc is not None and (bool(ev_doc.get("events")) or "power_source" in ev_doc))
    is_non_rigid_ch = any(k in ch_kinds for k in ("granular", "deform", "fracture", "fluid", "liquid"))
    is_bare_rigid_impact = (
        not is_mech_joint
        and not is_deform_or_fracture
        and "impact" in ch_kinds
        and not is_non_rigid_ch
        and "bare basin" not in ch_mats_flat
    )
    immersed_body = hints.get("immersed_body")
    basin_impact = any(kind == "impact" and "basin" in pair for kind, pair in gen_chs)
    if basin_impact and not is_non_rigid_ch and immersed_body == "egg":
        # A filled calcite shell strikes the floor of an empty vessel. Generic
        # collision boxes carry the dimensions and inertia of the specimen.
        floor = bodies.get("support", {}).get("floor_dims_m")
        dry = observation("solid_block_slide_impact", duration_s, n_samples, seed,
                          events=[DiscreteStrikeEvent(float(t), float(e)) for t, e in zip(t_d, ee_d)
                                  if 0 <= t < duration_s and e > 0],
                          primary_material="eggshell", secondary_material="ceramic",
                          provenance_note="shell_on_empty_basin")
        dry.primary_shape = "solid_sphere"
        dry.primary_radius_m = min(dry.specimen_dims_m or (.043,)) / 2
        dry.primary_material = "eggshell"
        dry.secondary_material = hints.get("receiver") or "ceramic"
        dry.secondary_shape = "flat_plate"
        dry.secondary_dims_m = floor or (2*vessel_r_m, 2*vessel_r_m, vessel_floor_h_m)
        dry.secondary_is_static = True
        dry.support_boundary_b = "fixed_static"
        return dry
    enter_branch_b = has_authored_ev_doc or is_bare_rigid_impact
    if enter_branch_b:
        ev_doc = ev_doc or {}
        raw_evs = list(ev_doc.get("events", []))
        if not raw_evs and np.any(ee_d > 1.0e-8):
            raw_evs = [
                {"time_s": float(t_d[i]), "energy_j": float(ee_d[i])}
                for i in np.flatnonzero(ee_d > 1.0e-8)
                if 0.0 <= float(t_d[i]) < duration_s
            ]
        power_src = str(ev_doc.get("power_source", "none"))
        poses = None
        pose_names = []
        fps_states = 30.0
        if "states_npz" in ev_files:
            sz = files.enter_context(np.load(ev_files["states_npz"], allow_pickle=True))
            if "poses_xyzw" in sz.files:
                cand_poses = np.asarray(sz["poses_xyzw"], dtype=np.float64)
                if cand_poses.ndim == 3 and cand_poses.shape[0] > 0 and cand_poses.shape[1] >= 2 and cand_poses.shape[2] >= 7:
                    poses = cand_poses
            if "object_order" in sz.files:
                pose_names = [str(n).lower() for n in sz["object_order"].astype(str)]
            fps_states = float(sz["fps"].item()) if "fps" in sz.files and float(sz["fps"].item()) > 0 else 30.0
            if isinstance(proto, dict) and _finite_num(proto.get("cup_height_m")) is not None and float(proto["cup_height_m"]) > 0:
                vessel_h_m = float(proto["cup_height_m"])
            elif poses is not None and poses.shape[0] > 0 and is_open_vessel:
                vessel_h_m = float(np.clip(abs(poses[0, 0, 2] - 0.060), 0.075, 0.180))

        loads = {}
        if geometry.get("support_boundary_b") == "rail_supported":
            loads = _measured_contact_loads(sdoc.get("variants", {}).get(ev_variant, {}), ev_files)
        if geometry.get("support_boundary_b") == "rail_supported" and poses is not None and len(poses):
            # The fixture is centered under the slab. Positions in a state
            # capture are in scene coordinates. Use the simulator's standard
            # tabletop center unless the config specifies another location.
            if "support" in pose_names:
                table_cfg = cfg_doc.get("scene", {}).get("table", {})
                center = table_cfg.get("init_state", {}).get("pos") or (0.5, 0.0, -0.025)
                offset = poses[0, pose_names.index("support"), :2] - center[:2]
                geometry["fixture_offset_m"] = tuple(offset)
        event_bins = {e.get("bin_120hz") for e in raw_evs if e.get("bin_120hz") is not None}
        claimed_bins: set[int] = set()
        parsed_events: list[DiscreteStrikeEvent] = []
        for e in raw_evs:
            te = float(e["time_s"])
            if not math.isfinite(te) or te < 0.0 or te >= duration_s:
                continue
            ej_raw = float(e.get("energy_j", 0.0))
            if not math.isfinite(ej_raw) or ej_raw < 0.0:
                continue
            r_xy = vessel_r_m if is_open_vessel else 0.0
            dz_rel = vessel_h_m if is_open_vessel else 0.0
            dx_rel = 0.0
            dy_rel = 0.0
            event_kd = e.get("contact_kd")
            tread = re.search(r"(?:^|[^a-z0-9])tread_?(\d+)(?:_|\b)", str(e.get("kind", "")).lower())
            step_index = int(tread[1]) if tread else None
            if poses is not None and poses.shape[1] >= 2:
                # Causal pose lookup: latest frame at or before strike time `te`.
                f_i = min(max(int(math.floor(te * fps_states + 1.0e-9)), 0), len(poses) - 1)
                if "specimen" in pose_names or "support" in pose_names or geometry:
                    ia = pose_names.index("specimen") if "specimen" in pose_names else 0
                    ib = pose_names.index("support") if "support" in pose_names else (1 if ia == 0 else 0)
                    if geometry and geometry.get("separate_slide_surface") and "catchplate" in pose_names:
                        ib = pose_names.index("catchplate")
                else:
                    # Legacy unnamed 2-body pose array convention: index 0 is receiver, index 1 is striker.
                    ia, ib = 1, 0
                receiver = poses[f_i, ib]
                rel = poses[f_i, ia, :3] - receiver[:3]
                # Express the contact consistently in the receiver frame using its inverse XYZW quaternion.
                quat = receiver[3:7]
                norm = float(np.linalg.norm(quat))
                if norm > 0.0:
                    xyz = -quat[:3] / norm
                    delta = 2.0 * np.cross(xyz, rel)
                    rel = rel + (quat[3] / norm) * delta + np.cross(xyz, delta)
                if geometry:
                    if (geometry.get("support_boundary_b") == "rail_supported" and
                            geometry.get("primary_shape") == "solid_cylinder" and norm > 0.0 and
                            np.linalg.norm(poses[f_i, ia, 3:7]) > 0.0):
                        from scipy.spatial.transform import Rotation
                        face = Rotation.from_quat(poses[f_i, ia, 3:7]).apply([0.0, 0.0, 1.0])
                        face = Rotation.from_quat(quat).inv().apply(face)
                        radius, height, _ = geometry["primary_dims_m"]
                        rel[:2] -= face[:2] * height / 2.0
                        # Pressure over rough asperities is biased toward the
                        # low edge. A flat punch has <x^2> = a^2/3.
                        roughness = resolve_si_material(geometry["secondary_material"]).surface_roughness_m
                        tilt = face[:2] * radius / max(roughness, 1e-12)
                        rel[:2] += radius * tilt / (3.0 + np.linalg.norm(tilt))
                    if geometry.get("secondary_shape") == "stair_tread" and step_index is None:
                        step_index = tread_at_point(proto.get("step_bounds_m", ()), rel,
                                                    bodies.get("support", {}).get("dims_m"))
                    if is_open_vessel and "floor_z" in proto and "tool_half_height" in proto:
                        rel[2] -= proto["tool_half_height"] + proto["floor_z"]
                dx_rel = float(rel[0])
                dy_rel = float(rel[1])
                r_xy = float(math.hypot(dx_rel, dy_rel))
                dz_rel = float(rel[2])
            if event_kd is None and step_index is not None:
                for collider, props in entries.items():
                    if re.search(rf"(?:^|/)tread_?{step_index}$", collider, re.I):
                        event_kd = props.get("kd")
                        break
            intervals = []
            index = e.get("bin_120hz")
            load_rec = None
            if index is not None and index in loads and index not in claimed_bins:
                load_rec = loads[index]
                seat_compliance = 0.0
                cur_idx = index
                while cur_idx in loads and cur_idx not in claimed_bins and (not intervals or cur_idx not in event_bins):
                    impulse, duration, peak, stamp, depth = loads[cur_idx]
                    claimed_bins.add(cur_idx)
                    if depth > 0.0:
                        seat_compliance = depth * duration / impulse if impulse > 0.0 else 0.0
                    # Intersect measured interval with [te, stamp + duration] so end time never shifts forward.
                    end_t = stamp + duration
                    rel_start = max(0.0, stamp - te)
                    eff_dur = max(0.0, end_t - max(stamp, te))
                    if eff_dur > 0.0:
                        intervals.append((rel_start, eff_dur, impulse / duration, seat_compliance))
                    cur_idx += 1
            parsed_events.append(
                DiscreteStrikeEvent(
                    time_s=te,
                    energy_j=ej_raw,
                    v_impact_m_s=e.get("v_impact_m_s"),
                    tau_c_s=e.get("contact_tau_s"),
                    rel_r_xy_m=r_xy,
                    event_role=e.get("kind", "primary"),
                    contact_kd=event_kd,
                    measured_load=load_rec[:3] if load_rec and load_rec[3] <= te else None,
                    load_intervals=tuple(intervals),
                    rel_dz_m=dz_rel,
                    rel_dx_m=dx_rel,
                    rel_dy_m=dy_rel,
                )
            )

        if is_open_vessel and power_src == "none":
            eff_kd = geometry.get("contact_kd", contact_kd) if geometry else contact_kd
            if mount_damping_ns_m is None:
                # The support meter includes the baseline cup contact dashpot.
                # Only excess support damping persists after striker separation.
                scale = geometry.get("source_damping_scale") or 1.0
                mount_damping_ns_m = eff_kd - 320.0 if scale <= 1.0 and (eff_kd or 0.0) > 350.0 else 0.0
            chime_pairs = [ms for _, ms in gen_chs if len(ms) >= 2]
            chime_p = str(chime_pairs[0][0]) if chime_pairs else "aluminum"
            chime_s = str(chime_pairs[0][1]) if chime_pairs else "steel"
            return observation(
                mechanism_kind="open_vessel_chime",
                mount_damping_ns_m=mount_damping_ns_m,
                table_material=table_material,
                table_dims_m=table_dims,
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                verified_non_contact=(len(parsed_events) == 0),
                primary_material=chime_p,
                secondary_material=chime_s,
                mass_kg=mass_kg,
                target_mass_kg=target_mass_kg,
                vessel_radius_m=vessel_r_m,
                vessel_height_m=vessel_h_m,
                vessel_floor_thickness_m=vessel_floor_h_m,
                contact_kd=eff_kd,
                events=parsed_events,
                provenance_note="3d_pose_strike_zone_causal",
            )

        if "thin_wood_shell" in ch_mats_flat:
            striker_mat = next((m for _, pair in gen_chs for m in pair
                                if m != "thin_wood_shell"), "vulcanized_rubber")
            return observation(
                mechanism_kind="hollow_box_lid_tap",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                verified_non_contact=(len(parsed_events) == 0),
                primary_material="thin_wood_shell",
                secondary_material=striker_mat,
                mass_kg=mass_kg,
                box_dims_m=box_dims_m,
                target_mass_kg=target_mass_kg,
                lid_thickness_m=lid_thickness,
                contact_kd=contact_kd,
                events=parsed_events,
                provenance_note=f"hollow_box_lid_striker={striker_mat}",
            )

        if "elastic_rubber" in ch_mats_flat or "woven_textile_mat" in ch_mats_flat:
            r_b = float(np.clip(((3.0 * mass_kg) / (4.0 * math.pi * 1150.0)) ** (1.0 / 3.0), 0.020, 0.055))
            bounce_pw = _causal_hold_to_48k(t_d, pw_d, n_samples) if (power_src != "none" and has_pw_meter) else np.zeros(0, dtype=np.float64)
            has_bounce_pw = bool(len(bounce_pw) and np.any(bounce_pw > 1.0e-8))
            return observation(
                mechanism_kind="elastic_bounce",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                verified_non_contact=(len(parsed_events) == 0 and not has_bounce_pw),
                primary_material="elastic_rubber",
                secondary_material=next((m for _, pair in gen_chs for m in pair
                                         if m != "elastic_rubber"), "woven_textile_mat"),
                support_dims_m=support_dims,
                mass_kg=mass_kg,
                rolling_radius_m=r_b,
                contact_kd=contact_kd,
                power_w_48k=bounce_pw,
                events=parsed_events,
                provenance_note="viscoelastic_rubber_bounce",
            )

        if "roll" in ch_kinds or "phenolic" in ch_mats_flat:
            roll_mats = next((ms for kind, ms in gen_chs if kind == "roll" and ms), ())
            striker = resolve_si_material(roll_mats[0] if roll_mats else "phenolic_sphere")
            surf_cand = resolve_si_material(roll_mats[1]) if len(roll_mats) > 1 else None
            # A sphere-on-sphere pair rolls on the supporting tabletop, never on the struck sphere.
            sec_is_sphere = (
                geometry.get("secondary_shape") == "solid_sphere"
                or bodies.get("support", {}).get("shape") == "solid_sphere"
            )
            if surf_cand is not None and not sec_is_sphere:
                surface = surf_cand
            else:
                surface = resolve_si_material(table_material or "hardwood")
            if sec_is_sphere:
                geometry.setdefault("support_table_material", surface.name)
            held_power = _causal_hold_to_48k(t_d, pw_d, n_samples)
            pw_48k = _causal_one_pole_lp(held_power, 0.005)
            pw_48k[held_power <= 0.0] = 0.0
            if poses is not None and poses.shape[1] >= 2:
                t_p = np.arange(len(poses), dtype=np.float64) / fps_states
                ia = pose_names.index("specimen") if "specimen" in pose_names else 0
                ib = pose_names.index("support") if "support" in pose_names else (1 if ia == 0 else 0)
                dp0 = np.diff(poses[:, ia, :2], axis=0, prepend=poses[:1, ia, :2]) * fps_states
                dp1 = np.diff(poses[:, ib, :2], axis=0, prepend=poses[:1, ib, :2]) * fps_states
                if sec_is_sphere:
                    # Both spheres roll over the stationary tabletop; measure rolling speed relative to table!
                    v_tot = np.maximum(np.hypot(dp0[:, 0], dp0[:, 1]), np.hypot(dp1[:, 0], dp1[:, 1]))
                else:
                    # Relative translational slip velocity against the supporting surface.
                    rel_dp = dp0 - dp1
                    v_tot = np.hypot(rel_dp[:, 0], rel_dp[:, 1])
                v_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_p, v_tot, n_samples), 0.005)
                v_48k = np.where(pw_48k > 1.0e-6, v_48k, 0.0)
            else:
                v_48k = pw_48k / max(contact_mu * mass_kg * 9.81, 1.0e-12)
            active_r = pw_48k > 1.0e-6
            load_48k = np.where(active_r, mass_kg * 9.81, 0.0)
            r_sph = spec_radius_m or (3.0 * mass_kg / (4.0 * math.pi * striker.density_kg_m3)) ** (1.0 / 3.0)
            return observation(
                mechanism_kind="solid_sphere_roll_collide",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                verified_non_contact=(not bool(np.any(active_r)) and len(parsed_events) == 0),
                primary_material=striker.name,
                secondary_material=surface.name,
                slide_surface_material=surface.name,
                support_length_m=table_length_m,
                table_dims_m=table_dims,
                contact_mu=contact_mu,
                contact_kd=contact_kd,
                mass_kg=mass_kg,
                rolling_radius_m=r_sph,
                load_n_48k=load_48k,
                travel_speed_48k=v_48k,
                power_w_48k=pw_48k,
                events=parsed_events,
                provenance_note="solid_sphere_roll_collision",
            )

        # Solid block / dishware / nesting / cascade impact + optional slide (preserve true scene materials!)
        def _resolve_rigid_mat(raw_m: str, default_m: str) -> str:
            try:
                return resolve_si_material(raw_m).name
            except KeyError:
                return material_name(raw_m) or default_m

        p_mat_b = "hardwood"
        s_mat_b = "wood_medium"
        slide_surf_mat = ""
        pairs = [(k, ms) for k, ms in gen_chs if len(ms) >= 2]
        if pairs:
            impact_pair = next((ms for k, ms in pairs if k == "impact"), pairs[0][1])
            p_mat_b = _resolve_rigid_mat(str(impact_pair[0]), "hardwood")
            s_mat_b = _resolve_rigid_mat(str(impact_pair[1]), "wood_medium")
        for ck_i, cm_i in gen_chs:
            if ck_i == "slide" and len(cm_i) >= 2:
                slide_surf_mat = _resolve_rigid_mat(str(cm_i[1]), s_mat_b)
                break
        if not slide_surf_mat:
            slide_surf_mat = s_mat_b

        # Stock volume uses the material of each body. The driver's wood
        # stock density prior accounts for species and moisture variation.
        def stock_length(name, mass, measured_density):
            mat = resolve_si_material(name)
            density = measured_density or (650.0 if mat.category == "wood" else mat.density_kg_m3)
            return (max(float(mass or 0.1), 1.0e-9) / density) ** (1.0 / 3.0)

        len_a_m = stock_length(p_mat_b, mass_kg, source_density_kg_m3)
        len_b_m = stock_length(s_mat_b, target_mass_kg, source_density_kg_m3 if s_mat_b == p_mat_b else None)
        held_power = _causal_hold_to_48k(t_d, pw_d, n_samples)
        pw_48k = _causal_one_pole_lp(held_power, 0.004)
        pw_48k[held_power <= 0.0] = 0.0
        if poses is not None and geometry.get("slide_body_is_secondary") and "support" in pose_names:
            t_p = np.arange(len(poses), dtype=np.float64) / fps_states
            xy = poses[:, pose_names.index("support"), :2]
            v_tot = np.linalg.norm(np.diff(xy, axis=0, prepend=xy[:1]), axis=1) * fps_states
            v_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_p, v_tot, n_samples), 0.005)
            v_48k = np.where(pw_48k > 1.0e-6, v_48k, 0.0)
        elif poses is not None and poses.shape[1] >= 2:
            t_p = np.arange(len(poses), dtype=np.float64) / fps_states
            ia = pose_names.index("specimen") if "specimen" in pose_names else 0
            ib = pose_names.index("support") if "support" in pose_names else (1 if ia == 0 else 0)
            dp0 = np.diff(poses[:, ia, :2], axis=0, prepend=poses[:1, ia, :2]) * fps_states
            dp1 = np.diff(poses[:, ib, :2], axis=0, prepend=poses[:1, ib, :2]) * fps_states
            if (geometry.get("primary_shape") == geometry.get("secondary_shape") == "solid_block"
                    and not geometry.get("secondary_is_static") and geometry.get("support_table_material")):
                v_tot = np.maximum(np.linalg.norm(dp0, axis=1), np.linalg.norm(dp1, axis=1))
            else:
                v_tot = np.linalg.norm(dp0 - dp1, axis=1)
            v_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_p, v_tot, n_samples), 0.005)
            v_48k = np.where(pw_48k > 1.0e-6, v_48k, 0.0)
        else:
            v_48k = pw_48k / max(contact_mu * mass_kg * 9.81, 1.0e-12)

        active_slide = pw_48k > 1.0e-6
        pw_48k[~active_slide] = 0.0
        v_48k[~active_slide] = 0.0
        load_48k = np.where(active_slide, mass_kg * 9.81, 0.0)

        mech_b = (
            "hollow_vessel_nesting"
            if ("stainless" in p_mat_b.lower() and "stainless" in s_mat_b.lower())
            else "solid_block_slide_impact"
        )
        return observation(
            mechanism_kind=mech_b,
            duration_s=duration_s,
            n_samples=n_samples,
            seed=seed,
            verified_non_contact=(not bool(np.any(active_slide)) and len(parsed_events) == 0),
            primary_material=p_mat_b,
            secondary_material=s_mat_b,
            slide_surface_material=slide_surf_mat,
            mass_kg=mass_kg,
            target_mass_kg=target_mass_kg,
            specimen_dims_m=specimen_dims,
            specimen_radius_m=spec_radius_m,
            support_dims_m=support_dims,
            table_dims_m=table_dims,
            table_material=table_material,
            char_length_m=len_a_m,
            target_char_length_m=len_b_m,
            support_length_m=table_length_m,
            contact_kd=contact_kd,
            contact_mu=contact_mu,
            load_n_48k=load_48k,
            travel_speed_48k=v_48k,
            slip_speed_48k=v_48k,
            power_w_48k=pw_48k,
            events=parsed_events,
            provenance_note=f"{mech_b}_{p_mat_b}_on_{s_mat_b}",
        )

    # =========================================================================
    # BRANCH C: Joint, Screw-Thread, Mortise-Lock, Ratchet, Latch, Tape & Cantilever
    # =========================================================================
    if is_mech_joint:
        in_win_d = (t_d >= 0.0) & (t_d < duration_s)
        has_drv_activity = bool(np.any(in_win_d)) and (
            float(np.max(pw_d[in_win_d])) > 1.0e-8 or float(np.sum(ee_d[in_win_d])) > 1.0e-8
        )

        def _local_dt(ts: np.ndarray, k: int, default_dt: float = 1.0 / 60.0) -> float:
            if k > 0 and k < len(ts):
                d = float(ts[k] - ts[k - 1])
                if math.isfinite(d) and d > 0.0:
                    return d
            return default_dt

        held_pw_j = _causal_hold_to_48k(t_d, pw_d, n_samples)
        pw_48k = _causal_one_pole_lp(held_pw_j, 0.008)
        pw_48k[held_pw_j <= 0.0] = 0.0

        # C.1: `_joint.npz` guided mechanisms (drawer, screw_thread, mortise_lock, hinge)
        if joint_npz_path.is_file():
            jz = files.enter_context(np.load(joint_npz_path, allow_pickle=True))
            if "signed_velocity" in jz.files:
                sv_signed = np.nan_to_num(np.asarray(jz["signed_velocity"], dtype=np.float64), nan=0.0)
                sv = np.abs(sv_signed)
                if len(sv) > 0:
                    t_j = _sidecar_times(jz, len(sv), 30.0, "Joint")
                    jm = _sidecar_metadata(jz)
                    in_win_j = (t_j >= 0.0) & (t_j < duration_s)

                    def normal_from_work(speed, active):
                        if "recorded_load_n" in jz.files:
                            measured = np.maximum(np.nan_to_num(np.asarray(jz["recorded_load_n"], dtype=np.float64), nan=0.0), 0.0)
                            if len(measured) == len(t_j):
                                return np.where(active, _causal_hold_to_48k(t_j, measured, n_samples), 0.0)
                        traction = np.abs(speed) * contact_mu
                        inferred = np.divide(pw_48k, traction, out=np.zeros_like(traction), where=active & (traction > 0.0))
                        # In absence of a measured clamp force, gravity supplies the preload.
                        return np.minimum(inferred, mass_kg*9.81)

                    if "drawer" in ch_mats_flat or "runner" in ch_mats_flat:
                        act_dr = in_win_j & (sv > 0.0012)
                        if not np.any(act_dr) and not has_drv_activity:
                            return observation(mechanism_kind="joint_lugre_and_seal", joint_submode="wood_drawer", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)
                        vs_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_j, sv_signed * act_dr, n_samples), 0.012)
                        act_dr_48k = _causal_hold_to_48k(t_j, act_dr.astype(np.float64), n_samples) > 0.5
                        vs_48k[~act_dr_48k] = 0.0
                        fn_48k = normal_from_work(vs_48k, act_dr_48k)
                        limits = jz.get("joint_limits_m", bodies.get("drawer", {}).get("joint_limits_m"))
                        if limits is None and cfg_doc.get("open_distance"):
                            limits = (-float(cfg_doc["open_distance"]), 0.)
                        if limits is None and bodies.get("drawer"):
                            # The authored closed position remains a known limit even
                            # when a partial asset inventory omits the open stop.
                            limits = (-math.inf, 0.)
                        pos = jz.get("joint_position_m", jz.get("joint_position"))
                        events = _drawer_stops(t_j[in_win_j], sv_signed[in_win_j], mass_kg, limits,
                                              pos[in_win_j] if pos is not None else None,
                                              tolerance=cfg_doc.get("closed_tolerance", 0.))
                        return observation(
                            mechanism_kind="joint_lugre_and_seal",
                            joint_submode="wood_drawer",
                            duration_s=duration_s,
                            n_samples=n_samples,
                            seed=seed,
                            primary_material="wood_drawer_runner",
                            secondary_material="wood_medium",
                            load_n_48k=fn_48k,
                            slip_speed_48k=vs_48k,
                            power_w_48k=pw_48k,
                            events=events,
                            provenance_note="close_miked_wood_drawer_lugre",
                        )

                    if "thread" in ch_mats_flat or "screw" in ch_mats_flat:
                        flank = contact_parameters(entries, contact_pair_names(bodies), bodies,
                                                   receiver_children=("nut", "thread"))
                        contact_mu = flank.get("contact_mu", contact_mu)
                        # Strict causal active-twist gating: zero before first driver sample, no lookahead!
                        pw_on_j = _causal_zoh_at(t_d, pw_d, t_j)
                        radius = jm.get("radius_m")
                        if radius is None:
                            radius = bearing_radius(bodies.get("bulb", {}), mass_kg,
                                                    resolve_si_material("metal_screw_thread"))
                        linear = _joint_linear_velocity(sv_signed, jm.get("unit", "rad/s"), radius)
                        # Slip resolution in m/s, common to either recorder convention.
                        slip_resolution = .0004
                        act_tw = in_win_j & (abs(linear) > slip_resolution)
                        if not np.any(act_tw) and not has_drv_activity:
                            return observation(mechanism_kind="joint_lugre_and_seal", joint_submode="screw_thread", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)
                        v_tang_signed = linear*act_tw
                        vs_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_j, v_tang_signed, n_samples), 0.006)
                        active_48k = _causal_hold_to_48k(t_j, act_tw.astype(np.float64), n_samples) > 0.5
                        vs_48k[~active_48k] = 0.0
                        # Keep the meter as the energy drive. The speed resolution
                        # regularizes inferred force at a reversal or initial packet.
                        # Infer traction from collocated packet measurements. Dividing
                        # a fresh wattage by a lagging speed creates a fictitious clamp
                        # impulse at every start and reversal.
                        packet_speed = _causal_hold_to_48k(t_j, abs(linear), n_samples)
                        traction = contact_mu*np.maximum(packet_speed, slip_resolution)
                        fn_48k = np.divide(held_pw_j, traction, out=np.zeros_like(traction),
                                           where=active_48k & (traction > 0))
                        for channel in ("clamp_force_n", "recorded_load_n", "recorded_torque_nm", "torque_nm"):
                            if channel in jz:
                                force = np.abs(jz[channel])
                                if "torque" in channel:
                                    if contact_mu <= 0:
                                        break
                                    force = force / (radius*contact_mu)
                                fn_48k = _causal_hold_to_48k(t_j, force, n_samples)*active_48k
                                break
                        # Causal initial thread-catch tick at first in-window engagement using local elapsed dt.
                        events = [DiscreteStrikeEvent(float(t), float(e), event_role="thread_catch")
                                  for t,e in zip(t_d, ee_d) if 0 <= t < duration_s and e > 0.]
                        if not has_ee_meter and np.any(act_tw):
                            i0 = int(np.flatnonzero(act_tw)[0])
                            t0 = float(t_j[i0])
                            if 0.0 <= t0 < duration_s:
                                dt0 = _local_dt(t_j, i0)
                                events.append(DiscreteStrikeEvent(time_s=t0, energy_j=float(pw_on_j[i0]) * dt0, event_role="thread_catch"))
                        thread_power = held_pw_j if has_pw_meter else np.empty(0)
                        if has_pw_meter and not has_ee_meter:
                            thread_power, events = _partition_contact_meter(held_pw_j, events, .006)
                        product = (proto.get("coefficient_changes") or {}).get("approved_product_geometry") or {}
                        pitch = _finite_num(jm.get("pitch_m", product.get("pitch_m", proto.get("pitch_m"))))
                        return observation(
                            mechanism_kind="joint_lugre_and_seal",
                            joint_submode="screw_thread",
                            duration_s=duration_s,
                            n_samples=n_samples,
                            seed=seed,
                            joint_radius_m=radius, thread_pitch_m=max(0., pitch or 0.),
                            primary_material="metal_screw_thread",
                            secondary_material="copper_spring",
                            load_n_48k=fn_48k,
                            slip_speed_48k=vs_48k,
                            power_w_48k=thread_power,
                            events=events,
                            provenance_note="helical_thread_measured_twist",
                        )

                    if "key" in ch_mats_flat or "mortise" in ch_mats_flat:
                        rl = (
                            np.maximum(np.nan_to_num(np.asarray(jz["recorded_load_n"], dtype=np.float64), nan=0.0), 0.0)
                            if "recorded_load_n" in jz.files and len(jz["recorded_load_n"]) == len(sv)
                            else np.full_like(sv, mass_kg * 9.81)
                        )
                        peg = bodies.get("peg", {})
                        radius = jm.get("radius_m") or _finite_num(cfg_doc.get("peg_radius"))
                        if radius is None or radius <= 0.:
                            radius = (min(peg["dims_m"][:2])/2 if peg.get("dims_m") else
                                      bearing_radius(peg, mass_kg, resolve_si_material("brass_mortise_lock")))
                        linear = _joint_linear_velocity(sv_signed, jm.get("unit", "m/s"), radius)
                        fixture = bodies.get("socket", {})
                        reach = max(peg.get("dims_m") or (2*radius,)) + max(fixture.get("dims_m") or (radius,))/2
                        linear, rotation, available = _keyway_kinematics(
                            ev_files.get("control_trace"), jm, t_j, linear, radius, reach,
                            fixture.get("center_m"), mass_kg)
                        active = in_win_j & (rl > 0.) & (linear != 0.)
                        vs_48k = _causal_hold_to_48k(t_j, np.where(active, linear, 0.), n_samples)
                        fn_48k = _causal_hold_to_48k(t_j, np.where(active, rl, 0.), n_samples)
                        packet_work = np.minimum(contact_mu*rl*abs(linear), available)
                        friction = _causal_hold_to_48k(t_j, np.where(active, packet_work, 0.), n_samples)
                        # The insertion meter omits sub-resolution rotation. A
                        # measured force-speed pair independently resolves that work.
                        # Count overlapping measurements of the same port only once.
                        if has_pw_meter:
                            friction = (np.where(held_pw_j > 0., np.minimum(friction, held_pw_j), friction)
                                        if "recorded_load_n" in jz else np.minimum(friction, held_pw_j))

                        # Unloading a deflected contact releases at most its elastic
                        # energy and the work actually supplied during this stroke.
                        # Reserve that share locally, including on the unloading sample.
                        stiffness = _finite_num(cfg_doc.get("contact_ke"))
                        requests = []
                        if stiffness is not None and stiffness > 0.:
                            for k in np.flatnonzero(active[:-1] & (rl[1:] < rl[:-1])) + 1:
                                dt = _local_dt(t_j, k)
                                stored = (rl[k-1]**2 - rl[k]**2)/(2*stiffness)
                                # A driven cam can also load a detent through its angular
                                # stroke. Release only the fraction of reaction that fell.
                                unload = 1.-rl[k]/rl[k-1]
                                cam_work = contact_mu*rl[k-1]*rotation[k-1]*dt*unload
                                supplied = packet_work[k-1]*dt
                                requests.append(DiscreteStrikeEvent(float(t_j[k]), min(stored+cam_work, supplied),
                                                                    event_role="detent_release"))
                        pw_mortise_48k, events = _partition_contact_meter(friction, requests, .010)
                        return observation(
                            mechanism_kind="joint_lugre_and_seal",
                            joint_submode="mortise_lock",
                            joint_radius_m=radius,
                            duration_s=duration_s,
                            n_samples=n_samples,
                            seed=seed,
                            primary_material="brass_mortise_lock",
                            secondary_material="steel",
                            load_n_48k=fn_48k,
                            slip_speed_48k=vs_48k,
                            power_w_48k=pw_mortise_48k,
                            events=events,
                            provenance_note="loaded_keyway_slide_and_detent_release",
                        )

                    if "hinge" in scene_keys or "hinge" in ch_mats_flat:
                        pw_on_h = _causal_zoh_at(t_d, pw_d, t_j)
                        if "recorded_load_n" in jz.files and len(jz["recorded_load_n"]) == len(t_j):
                            rl_h = np.maximum(np.nan_to_num(np.asarray(jz["recorded_load_n"], dtype=np.float64), nan=0.0), 0.0)
                            act_h = in_win_j & ((sv > 1.0e-4) | ((sv > 1.0e-6) & (rl_h > 0.01) & (pw_on_h > 1.0e-8)))
                        else:
                            act_h = in_win_j & (sv > 1.0e-4)
                        if not np.any(act_h) and not has_drv_activity:
                            return observation(mechanism_kind="joint_lugre_and_seal", joint_submode="hinge", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)
                        bearing = resolve_si_material("lubricated_hinge_bearing")
                        radius = jm.get("radius_m") or bearing_radius(bodies.get("hinge", {}), mass_kg, bearing)
                        speed_signed = _causal_hold_to_48k(t_j, _joint_linear_velocity(sv_signed, jm.get("unit", "rad/s"), radius)*act_h, n_samples)
                        active_h = _causal_hold_to_48k(t_j, act_h.astype(np.float64), n_samples) > 0.5
                        speed_signed[~active_h] = 0.0
                        # Gate raw power by active_h BEFORE causal LP and reset LP state across rest gaps
                        # so stationary power never bleeds onto the first moving sample!
                        raw_pw_h = np.where(active_h, held_pw_j, 0.0)
                        pw_h_48k = np.zeros(n_samples, dtype=np.float64)
                        starts_h = np.flatnonzero(active_h & np.r_[True, ~active_h[:-1]])
                        ends_h = np.flatnonzero(active_h & np.r_[~active_h[1:], True]) + 1
                        for s0_h, s1_h in zip(starts_h, ends_h):
                            pw_h_48k[s0_h:s1_h] = _causal_one_pole_lp(raw_pw_h[s0_h:s1_h], 0.008)
                        pw_h_48k[raw_pw_h <= 0.0] = 0.0
                        if "recorded_load_n" in jz.files and len(jz["recorded_load_n"]) == len(t_j):
                            measured_h = np.maximum(np.nan_to_num(np.asarray(jz["recorded_load_n"], dtype=np.float64), nan=0.0), 0.0)
                            fn_h_48k = np.where(active_h, _causal_hold_to_48k(t_j, measured_h, n_samples), 0.0)
                        else:
                            traction_h = np.abs(speed_signed) * contact_mu
                            fn_h_48k = np.minimum(mass_kg*9.81, np.divide(pw_h_48k, traction_h, out=np.zeros_like(traction_h), where=active_h & (traction_h > 0.0)))
                        return observation(
                            "joint_lugre_and_seal", duration_s, n_samples, seed,
                            joint_submode="hinge",
                            joint_radius_m=radius,
                            primary_material=bearing.name,
                            secondary_material=bearing.name,
                            slip_speed_48k=speed_signed,
                            load_n_48k=fn_h_48k,
                            power_w_48k=pw_h_48k,
                            provenance_note="measured_hinge_rotation",
                        )

        # Delivery meters remain on their own clock when pose/force traces are
        # unavailable. Preserve every metered event on its recorded timestamp.
        thread = "thread" in ch_mats_flat or "screw" in ch_mats_flat
        insertion = "key" in ch_mats_flat or "mortise" in ch_mats_flat
        if thread or insertion or "hinge" in scene_keys or any(tok in ch_mats_flat for tok in ("drawer", "hinge", "runner")):
            sub = ("screw_thread" if thread else "mortise_lock" if insertion else
                   "wood_drawer" if any(tok in ch_mats_flat for tok in ("drawer", "runner")) else "hinge")
            material = {"screw_thread":"metal_screw_thread", "mortise_lock":"brass_mortise_lock",
                        "wood_drawer":"wood_drawer_runner", "hinge":"lubricated_hinge_bearing"}[sub]
            role = "thread_catch" if thread else "key_entry" if insertion else "primary"
            radius = bearing_radius(bodies.get("bulb" if thread else "hinge", {}), mass_kg,
                                    resolve_si_material(material)) if sub in {"screw_thread", "hinge"} else None
            return observation("joint_lugre_and_seal", duration_s, n_samples, seed,
                joint_submode=sub, primary_material=material, secondary_material=material,
                mass_kg=mass_kg, joint_radius_m=radius, contact_mu=contact_mu,
                power_w_48k=held_pw_j if thread else pw_48k, verified_non_contact=not has_drv_activity,
                events=[DiscreteStrikeEvent(float(t), float(e), event_role=role)
                        for t,e in zip(t_d, ee_d) if 0 <= t < duration_s and e > 0])

        body_name = next((name for name, body in sc.items() if name != "robot"
                          and isinstance(body, dict) and body.get("actuators")), None)
        links = bodies.get(body_name, {}).get("joint_links", {})
        drives = runtime_joint_drives(sc[body_name], links) if body_name else {}
        springs = {name: pair for name, pair in drives.items()
                   if pair[0] and ("spring" in name or len(drives) == 1)}
        # Parallel symmetric springs have a common opening coordinate. Each
        # contributes its own force and dashpot to that coordinate.
        spring_k = sum(k for k, c in springs.values()) or None
        spring_c = sum(c for k, c in springs.values()) if springs and all(
            c is not None for k, c in springs.values()) else None
        ports = dict(spring_stiffness_n_m=spring_k, spring_damping_ns_m=spring_c)
        if springs and all(n in links for n in springs):
            ports["spring_moving_mass_kg"] = sum(links[n]["mass_kg"] for n in springs)
            faces = [links[n]["dims_m"] for n in springs if "dims_m" in links[n]]
            if faces:
                ports["spring_face_dims_m"] = max(faces, key=math.prod)
        native_path = ev_files.get("native_npz")
        if resources.get("native_evidence") and native_path is None:
            slug = str(row.get("id", "")).replace("/", "_")
            native_path = Path(resources["native_evidence"])/f"{slug}_{ev_variant}_native.npz"
        state, joints = (_native_articulation(native_path, body_name, t_d, src_sha, vid_sha)
                         if body_name else ({}, None))

        # C.2: Cork bottle Helmholtz decompression pop (strictly causal role & post-pop gating)
        if "cork" in ch_mats_flat or "bottle" in ch_mats_flat:
            if not has_drv_activity:
                return observation(mechanism_kind="joint_lugre_and_seal", joint_submode="cork_bottle", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)
            events = []
            nz_ee = np.flatnonzero(ee_d > 1.0e-8)
            clock, height = _motion_coordinate(ev_files, "cork_bottom_z_m")
            velocity = (_causal_zoh_at(clock, np.r_[0., np.diff(height)/np.diff(clock)], t_d)
                        if len(clock) else np.zeros_like(t_d))
            for idx_e in nz_ee:
                te = float(t_d[idx_e])
                if te < 0.0 or te >= duration_s:
                    continue
                e_val = float(ee_d[idx_e])
                role = "cork_pop" if velocity[idx_e] > 0 else "cork_seat"
                events.append(DiscreteStrikeEvent(time_s=te, energy_j=e_val, event_role=role))
            # Mute friction after each cork_pop until any subsequent cork_seat re-engages the neck.
            pop_intervals = []
            in_popped = False
            pop_start = 0
            for ev in sorted(events, key=lambda x: x.time_s):
                ks = min(n_samples, max(0, int(math.ceil(ev.time_s * SR))))
                if ev.event_role == "cork_pop" and not in_popped:
                    in_popped = True
                    pop_start = ks
                elif ev.event_role == "cork_seat" and in_popped:
                    pop_intervals.append((pop_start, ks))
                    in_popped = False
            if in_popped:
                pop_intervals.append((pop_start, n_samples))
            for a_i, b_i in pop_intervals:
                pw_48k[a_i:b_i] = 0.0
            slip = _causal_hold_to_48k(t_d, velocity, n_samples)
            load = np.divide(pw_48k, contact_mu*abs(slip), out=np.zeros_like(slip),
                             where=(contact_mu*abs(slip) > 0.))
            return observation(
                load_n_48k=load, slip_speed_48k=slip,
                mechanism_kind="joint_lugre_and_seal",
                joint_submode="cork_bottle",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="cork",
                secondary_material="glass",
                seal_pressure_scale=1.0,
                power_w_48k=pw_48k,
                events=events,
                provenance_note="video_aligned_cork_lugre_and_helmholtz_pop",
            )

        # C.3: Ratchet pawl clicks
        if "ratchet" in ch_mats_flat or "pawl" in ch_mats_flat:
            if not has_drv_activity:
                return observation(mechanism_kind="joint_lugre_and_seal", joint_submode="ratchet_pawl", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)
            events = [
                DiscreteStrikeEvent(
                    time_s=float(t_d[i]),
                    energy_j=float(ee_d[i]),
                    event_role="pawl_click",
                )
                for i in np.flatnonzero(ee_d > 1.0e-8)
                if 0.0 <= float(t_d[i]) < duration_s
            ]
            return observation(
                mechanism_kind="joint_lugre_and_seal",
                joint_submode="ratchet_pawl",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="steel",
                secondary_material="steel",
                power_w_48k=pw_48k,
                events=events,
                **ports,
                **(dict(load_n_48k=_causal_hold_to_48k(t_d, state["max_tooth_force"], n_samples),
                        slip_speed_48k=_causal_hold_to_48k(t_d, state["travel_speed"], n_samples))
                   if "max_tooth_force" in state and "travel_speed" in state else {}),
                provenance_note=f"ratchet_pawl_{len(events)}clicks",
            )

        # C.4: Retractable steel tape measure (strictly causal stop vs tick labeling)
        if "retractable strip" in ch_mats_flat:
            if not has_drv_activity:
                return observation(mechanism_kind="joint_lugre_and_seal", joint_submode="tape_measure", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)
            nz_ee = [int(i) for i in np.flatnonzero(ee_d > 1.0e-8) if 0.0 <= float(t_d[i]) < duration_s]
            events = []
            clock, extension = _motion_coordinate(ev_files, "extension_m")
            blade = _causal_zoh_at(clock, extension, t_d) if len(clock) else None
            prev_energy = 0.0
            for i_e in nz_ee:
                te = float(t_d[i_e])
                ej = float(ee_d[i_e])
                # Causal stop criterion: a stop hook impact releases substantially more energy than a strip tick
                # or occurs on sharp power arrest from prior retraction power.
                prior_pw = float(pw_d[i_e - 1]) if i_e > 0 else 0.0
                cur_pw = float(pw_d[i_e])
                is_stop = (ej >= 0.002) or (prev_energy > 0.0 and ej > 3.5 * prev_energy) or (prior_pw > 0.01 and cur_pw <= 0.1 * prior_pw)
                if blade is not None and i_e > 0:
                    # Contact packet at the original seated extension during
                    # return (the arrest can be reported one frame later).
                    is_stop = (math.isclose(blade[i_e], extension[0], abs_tol=1.e-12)
                               and np.any(blade[:i_e] > extension[0]))
                events.append(
                    DiscreteStrikeEvent(
                        time_s=te,
                        energy_j=ej,
                        event_role="tape_stop" if is_stop else "strip_tick",
                    )
                )
                prev_energy = ej if prev_energy <= 0.0 else 0.7 * prev_energy + 0.3 * ej
            return observation(
                mechanism_kind="joint_lugre_and_seal",
                joint_submode="tape_measure",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="steel",
                secondary_material="rigid_chute",
                power_w_48k=pw_48k,
                events=events,
                provenance_note="retractable_steel_strip_and_stop",
            )

        # C.5: Plucked clamped steel cantilever beam (check archived releases BEFORE silence gate!)
        if "steel beam" in ch_mats_flat or ("clamp" in ch_mats_flat and "beam" in scene_keys):
            el_evs = _lookup_elastic_release_by_sha(src_sha, vid_sha, len(t_d), resources.get("elastic_evidence"))
            if not has_drv_activity and not el_evs and joints is None:
                return observation(mechanism_kind="joint_lugre_and_seal", joint_submode="cantilever_pluck", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)
            fps_auth = _finite_num(drv_extra_meta.get("fps")) or (_finite_num(row.get("fps")))
            if fps_auth is not None and fps_auth > 0.0:
                fps_el = fps_auth
            elif len(t_d) > 1 and float(t_d[1] - t_d[0]) > 0.0:
                fps_el = float(round(1.0 / float(t_d[1] - t_d[0])))
            else:
                fps_el = 30.0
            t_origin = float(t_d[0]) if len(t_d) else 0.0
            events = []
            if el_evs is not None:
                for e_obj in el_evs:
                    te = float(e_obj["time_s"]) if _finite_num(e_obj.get("time_s")) is not None else (t_origin + float(e_obj["frame"]) / max(fps_el, 1.0))
                    ej = float(e_obj.get("energy_j") or 0.0)
                    if 0.0 <= te < duration_s and ej > 0.0:
                        events.append(DiscreteStrikeEvent(time_s=te, energy_j=ej, event_role="cantilever_pluck"))
            else:
                # Consume discrete measured release packets first.
                for i in np.flatnonzero(ee_d > 1.0e-8):
                    ti = float(t_d[i])
                    if 0.0 <= ti < duration_s:
                        events.append(DiscreteStrikeEvent(time_s=ti, energy_j=float(ee_d[i]), event_role="cantilever_pluck"))
                if joints is not None and spring_k and "hand_load" in state:
                    # A freed tip starts with the previous constrained deflection.
                    held = state["hand_load"] > 0.
                    for i in np.flatnonzero(held[:-1] & ~held[1:]) + 1:
                        energy = .5*spring_k*float(joints[i-1, 0])**2
                        if ee_d[i] == 0 and energy > 0 and t_d[i] < duration_s:
                            events.append(DiscreteStrikeEvent(float(t_d[i]), energy, event_role="cantilever_pluck"))
            beam_dims, beam_damping = _beam_parameters(proto)
            return observation(
                mechanism_kind="joint_lugre_and_seal",
                joint_submode="cantilever_pluck",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="steel",
                secondary_material="steel",
                beam_dims_m=beam_dims,
                beam_damping_ns_m=spring_c if spring_c is not None else beam_damping,
                **ports,
                power_w_48k=pw_48k,
                events=events,
                provenance_note="euler_bernoulli_clamped_cantilever",
            )

        # C.6: Copper-jaw tight plug extraction (causal single-fire unloading state machine)
        if "copper" in ch_mats_flat or "plug" in scene_keys:
            if not has_drv_activity and joints is None:
                return observation(mechanism_kind="joint_lugre_and_seal", joint_submode="interference_plug", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)
            events = []
            load = np.zeros_like(t_d)
            slip = np.zeros_like(t_d)
            if joints is not None and len(springs) == joints.shape[1] and "shaft_force" in state:
                # The symmetric spring sum is permutation invariant when the
                # archived joint matrix omits its column names.
                if "joint_names" in state:
                    stiffness = np.array([springs[n][0] for n in state["joint_names"]])
                elif len({pair[0] for pair in springs.values()}) == 1:
                    stiffness = next(iter(springs.values()))[0]
                else:
                    raise ValueError("Asymmetric jaws require named joint displacement channels")
                stored = .5*np.sum(stiffness*joints**2, axis=1)
                engaged = state["shaft_force"] > 0.
                load = np.where(engaged, np.sum(stiffness*abs(joints), axis=1), 0.)
                slip = np.where(engaged, state["plug_speed"], 0.)
                for i in np.flatnonzero(engaged[:-1] & ~engaged[1:]) + 1:
                    released = stored[i-1] - stored[i]
                    if released > 0 and t_d[i] < duration_s:
                        events.append(DiscreteStrikeEvent(float(t_d[i]), float(released), event_role="jaw_snap"))
            work = np.minimum(pw_d, contact_mu*load*abs(slip))
            return observation(
                mechanism_kind="joint_lugre_and_seal",
                joint_submode="interference_plug",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="copper_spring",
                secondary_material="steel",
                **ports,
                load_n_48k=_causal_hold_to_48k(t_d, load, n_samples),
                slip_speed_48k=_causal_hold_to_48k(t_d, slip, n_samples),
                power_w_48k=_causal_hold_to_48k(t_d, work, n_samples),
                events=events,
                provenance_note="video_aligned_plug_draw_and_unloading_snap",
            )

        # C.7: Measured guide travel and discrete detent releases.
        if "spring steel" in ch_mats_flat:
            el_evs = _lookup_elastic_release_by_sha(src_sha, vid_sha, len(t_d), resources.get("elastic_evidence"))
            if not has_drv_activity and not el_evs:
                return observation(mechanism_kind="joint_lugre_and_seal", joint_submode="spring_latch", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)
            fps_auth = _finite_num(drv_extra_meta.get("fps")) or _finite_num(row.get("fps"))
            if fps_auth is not None and fps_auth > 0.0:
                fps_el = fps_auth
            elif len(t_d) > 1 and float(t_d[1] - t_d[0]) > 0.0:
                fps_el = float(round(1.0 / float(t_d[1] - t_d[0])))
            else:
                fps_el = 30.0
            t_origin = float(t_d[0]) if len(t_d) else 0.0
            events = []
            if el_evs is not None:
                for e_obj in el_evs:
                    te = float(e_obj["time_s"]) if _finite_num(e_obj.get("time_s")) is not None else (t_origin + float(e_obj["frame"]) / max(fps_el, 1.0))
                    ej = float(e_obj.get("energy_j") or 0.0)
                    if 0.0 <= te < duration_s and ej > 0.0:
                        events.append(DiscreteStrikeEvent(time_s=te, energy_j=ej, event_role="button_click"))
            else:
                measured_latch = [
                    DiscreteStrikeEvent(time_s=float(t_d[i]), energy_j=float(ee_d[i]), event_role="latch_snap")
                    for i in np.flatnonzero(ee_d > 1.0e-8)
                    if 0.0 <= float(t_d[i]) < duration_s
                ]
                events.extend(measured_latch)
            if {"item_support", "item_z", "item_inside", "lifted"} <= state.keys():
                # First support of a descending item inside the case. Ignore
                # solver contact chatter while an already seated item settles.
                item_mass = bodies.get("item", {}).get("mass_kg", 0.)
                loaded = (state["item_support"] > 0) & (state["item_inside"] > 0)
                for i in np.flatnonzero(~loaded[:-1] & loaded[1:]) + 1:
                    if state["lifted"][i] and state["item_z"][i] < state["item_z"][i-1]:
                        vz = (state["item_z"][i] - state["item_z"][i-1])/_local_dt(t_d, i)
                        energy = .5*item_mass*vz**2
                        if energy > 0 and t_d[i] < duration_s:
                            events.append(DiscreteStrikeEvent(float(t_d[i]), float(energy),
                                                              v_impact_m_s=abs(vz), event_role="item_seat"))
                        break
            # A smooth power maximum is not evidence of an impact. Only
            # a recorded release packet or elastic return can excite the stop.
            watts = np.zeros_like(t_d)
            travel = np.zeros_like(t_d)
            angular = np.zeros_like(t_d)
            if joints is not None:
                if "lid_speed" in state:
                    hinge_c = drives.get("lid_hinge", (None, None))[1] or 0.
                    angular = np.where(state["lid_robot"] > 0, state["lid_speed"], 0.)
                    watts = hinge_c*angular**2
                elif "pawl_speed" in state:
                    travel = np.where((state["barb_force"] > 0) & (state["snapped"] == 0), state["pawl_speed"], 0.)
                    watts = (spring_c or 0.)*travel**2
                elif joints.shape[1] == 1:
                    dt = np.diff(t_d)
                    travel[1:] = np.divide(np.diff(joints[:, 0]), dt, out=np.zeros_like(dt), where=dt>0)
                    watts = (spring_c or 0.)*travel**2
            travel_work = _causal_hold_to_48k(t_d, np.minimum(watts, pw_d), n_samples)
            return observation(
                mechanism_kind="joint_lugre_and_seal",
                joint_submode="spring_latch",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="copper_spring",
                secondary_material="steel",
                **ports,
                power_w_48k=travel_work,
                travel_speed_48k=_causal_hold_to_48k(t_d, travel, n_samples),
                angular_speed_48k=_causal_hold_to_48k(t_d, angular, n_samples),
                events=sorted(events, key=lambda event: event.time_s),
                provenance_note=f"spring_steel_detent_{len(events)}snaps",
            )

        # C.8: Lubricated cabinet hinge (`lubricated_hinge_bearing` preset!)
        if not has_drv_activity:
            return observation(mechanism_kind="joint_lugre_and_seal", joint_submode="hinge", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)
        return observation(
            mechanism_kind="joint_lugre_and_seal",
            joint_submode="hinge",
            duration_s=duration_s,
            n_samples=n_samples,
            seed=seed,
            primary_material="lubricated_hinge_bearing",
            secondary_material="lubricated_hinge_bearing",
            power_w_48k=pw_48k,
            provenance_note="lubricated_hinge_lugre",
        )

    # =========================================================================
    # BRANCH D: Planar Rotational Wood Spin (`ch_kinds == ["slide"]` without `contact_npz`, `deform`, or `fabric`)
    # =========================================================================
    if ch_kinds == ["slide"] and "wood" in ch_mats_flat and "fabric" not in ch_mats_flat:
        in_win_d = (t_d >= 0.0) & (t_d < duration_s)
        if not np.any(in_win_d) or float(np.max(pw_d[in_win_d])) <= 1.0e-8:
            return observation(mechanism_kind="planar_guided_slide", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)
        held_pw = _causal_hold_to_48k(t_d, pw_d, n_samples)
        # The meter reports work per control interval. Release that energy
        # causally over a contact renewal time, including between solver packets.
        cadence = float(drv["dt"].item()) if "dt" in drv else 1/SR
        if not math.isfinite(cadence) or cadence <= 0:
            raise ValueError("Invalid driver cadence")
        face_radius = spec_radius_m or (min(specimen_dims[:2])/2 if specimen_dims else None)
        tau = cadence
        if face_radius and contact_mu > 0.:
            # For a circular face, I=mR?/2 and Coulomb torque=2*mu*N*R/3.
            # Use the time for friction to change the angle by one radian.
            tau = max(cadence, math.sqrt(1.5*face_radius/(9.81*contact_mu)))
        pw_48k = _causal_one_pole_lp(held_pw, max(tau, 1/SR))
        # Keep metered watts authoritative: mu * N * v == pw_48k.
        load_48k = np.where(pw_48k > 1.0e-8, max(float(mass_kg), 1.0e-4) * 9.81, 0.0)
        traction = contact_mu * load_48k
        slip_48k = np.divide(pw_48k, traction, out=np.zeros_like(pw_48k), where=traction > 0.0)
        return observation(
            mechanism_kind="planar_guided_slide",
            slide_submode="wood_spin",
            specimen_dims_m=specimen_dims,
            support_dims_m=support_dims,
            table_dims_m=table_dims,
            contact_mu=contact_mu,
            contact_kd=contact_kd,
            duration_s=duration_s,
            n_samples=n_samples,
            seed=seed,
            primary_material="hardwood",
            secondary_material="wood_medium",
            mass_kg=mass_kg,
            support_length_m=support_length_m,
            load_n_48k=load_48k,
            slip_speed_48k=slip_48k,
            travel_speed_48k=slip_48k,
            power_w_48k=pw_48k,
            provenance_note="planar_wood_rotational_spin",
        )

    # =========================================================================
    # BRANCH E: Granular Flows, Rakes, Trays, Drops & Water Plunges (`granular` in ch_kinds)
    # =========================================================================
    # Sampling noise belongs to the immutable material/channel setup (order/duplicate invariant).
    continuum_seed = zlib.crc32(repr(tuple(sorted(set(gen_chs)))).encode("utf-8"))
    if "granular" in ch_kinds:
        seed = continuum_seed
        in_win_d = (t_d >= 0.0) & (t_d < duration_s)
        arr_obs_raw = _lookup_arrival_proxy_by_sha(vid_sha, src_json_doc=src_json_doc, extra_meta=drv_extra_meta,
                                                  row=row, arrival_root=resources.get("arrivals"))
        arr_obs: list[dict[str, Any]] | None = None
        if isinstance(arr_obs_raw, list):
            valid_arr = []
            for rec in arr_obs_raw:
                if isinstance(rec, dict) and _finite_num(rec.get("time_s")) is not None:
                    valid_arr.append(rec)
            arr_obs = valid_arr if valid_arr else None
        from .deformation_evidence import stock_scene
        from .granular_evidence import solver_contacts
        scene = src_json_doc or {}
        motion = ev_files.get("motion_json")
        if not isinstance(scene.get("simulation"), dict) or not scene["simulation"].get("source_geometry"):
            anchor = {"_resolved_path": str(motion)} if motion else src_json_doc
            scene = stock_scene(canonical_root, dict(row, video_sha256=vid_sha), anchor)
        if not motion and src_json_doc and src_json_doc.get("samples") and src_json_doc.get("_resolved_path"):
            motion = Path(src_json_doc["_resolved_path"])
        if not motion and scene.get("_resolved_path"):
            manifest = Path(scene["_resolved_path"])
            candidate = manifest.parent/"evidence"/(manifest.stem+"_authored_robot_motion.json")
            if candidate.is_file():
                motion = candidate
        if isinstance(scene.get("simulation"), dict) and scene["simulation"].get("source_geometry") and motion:
            obs = observation(mechanism_kind="granular_flow", duration_s=duration_s, n_samples=n_samples, seed=seed)
            solved = solver_contacts(obs, scene, config_document(motion).get("samples", []), row,
                                     drv_extra_meta, gen_chs, t_d, pw_d, ee_d, arr_obs)
            if solved is not None:
                return solved
        has_pos_arrival = bool(
            arr_obs and any(
                0.0 <= float(x["time_s"]) < duration_s and float(x.get("kinetic_arrival_j", 0.0) or 0.0) > 1.0e-8
                for x in arr_obs
            )
        )
        has_win_drv = bool(np.any(in_win_d)) and (
            float(np.max(pw_d[in_win_d])) > 1.0e-8 or float(np.sum(ee_d[in_win_d])) > 1.0e-8
        )
        if not has_win_drv and not has_pos_arrival:
            return observation(mechanism_kind="granular_flow", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)

        nz_ee = np.flatnonzero(in_win_d & (ee_d > 1.0e-9))
        held_pw_e = _causal_hold_to_48k(t_d, pw_d, n_samples)
        pw_48k = _causal_one_pole_lp(held_pw_e, 0.015)
        sim_doc = src_json_doc.get("simulation", {}) if isinstance(src_json_doc, dict) and isinstance(src_json_doc.get("simulation"), dict) else {}
        sim_bed_count = int(sim_doc["bed_count"]) if "bed_count" in sim_doc else -1
        # Check explicit water_coupling across driver extra_meta, row, and source JSON before channel fallback.
        wc_explicit = None
        for wc_src in (drv_extra_meta, row, src_json_doc):
            if isinstance(wc_src, dict) and "water_coupling" in wc_src and wc_src["water_coupling"] is not None:
                wc_explicit = bool(wc_src["water_coupling"])
                break
        has_water_coupling = wc_explicit if wc_explicit is not None else ("fluid" in ch_kinds)

        # Detect resolved particle material/radius from USD/config or solver source_geometry metadata.
        resolved_particles = [
            body for name, body in sorted(bodies.items())
            if re.fullmatch(r"(?:bead|heap|scoop|rake)_\d+", name) and body.get("dims_m")
        ]
        resolved_particle_mat = resolved_particles[0].get("material") if resolved_particles else None
        src_geom_r = None
        if isinstance(sim_doc.get("source_geometry"), dict):
            src_geom_r = _finite_num(sim_doc["source_geometry"].get("radius"))

        def _apply_arrival_budget(base_obs: CausalSceneObservation) -> CausalSceneObservation:
            """Apply coarse DEM scaling & strictly causal arrival reconciliation without erasing independent work."""
            if resolved_particle_mat:
                base_obs.primary_material = resolved_particle_mat
            if base_obs.grain_radius_m is None and src_geom_r is not None and src_geom_r > 0.0:
                base_obs.grain_radius_m = src_geom_r
            sources = (sim_doc, drv_extra_meta.get("simulation"), drv_extra_meta,
                       row.get("simulation"), row, src_json_doc)
            radius = next((_finite_num(src.get("sim_grain_radius_m")) for src in sources
                           if isinstance(src, dict) and _finite_num(src.get("sim_grain_radius_m")) is not None), None)
            if radius is not None and radius > 0.0:
                grain = resolve_si_material(base_obs.primary_material)
                # Never divide sim_grain_radius_m by itself when obs.grain_radius_m came from the DEM collider;
                # scale coarse particle mass down consistently by 1 / grain_rate_scale so physical density is preserved!
                converted_from_coarse = (
                    base_obs.sim_grain_radius_m is not None
                    and math.isclose(radius, base_obs.sim_grain_radius_m, rel_tol=1.0e-3)
                    and grain.grain_radius_m > 0.0
                )
                if converted_from_coarse:
                    true_r = grain.grain_radius_m
                    base_obs.grain_radius_m = true_r
                else:
                    true_r = base_obs.grain_radius_m or grain.grain_radius_m or 0.004
                base_obs.grain_rate_scale = infer_coarse_dem_rate_scale(radius, true_r)
                if base_obs.grain_rate_scale > 1.0 and base_obs.grain_mass_kg is not None:
                    if (
                        converted_from_coarse
                        or (base_obs.sim_grain_mass_kg is not None
                            and math.isclose(base_obs.grain_mass_kg, base_obs.sim_grain_mass_kg, rel_tol=1.0e-3))
                    ):
                        base_obs.grain_mass_kg = float(base_obs.grain_mass_kg) / float(base_obs.grain_rate_scale)
                if not len(base_obs.grain_rate_hz_48k):
                    arrivals = np.zeros(n_samples, dtype=np.float64)
                    if len(nz_ee):
                        for i in nz_ee:
                            sample = int(math.floor(float(t_d[i]) * SR))
                            if 0 <= sample < n_samples:
                                arrivals[sample] += SR
                    elif arr_obs:
                        for x in arr_obs:
                            if float(x.get("kinetic_arrival_j", 0.0) or 0.0) > 1.0e-8:
                                sample = int(math.floor(float(x["time_s"]) * SR))
                                if 0 <= sample < n_samples:
                                    arrivals[sample] += SR
                    base_obs.grain_rate_hz_48k = _causal_one_pole_lp(arrivals, 0.018)
            if not arr_obs:
                return base_obs

            # Sort arrivals chronologically and reconcile strikes causally without retroactively debiting past bed power.
            sorted_ar = sorted(arr_obs, key=lambda x: float(x["time_s"]))
            t_ar = np.asarray([float(x["time_s"]) for x in sorted_ar], dtype=np.float64)
            e_ar_orig = np.maximum(np.asarray([float(x.get("kinetic_arrival_j", 0.0) or 0.0) for x in sorted_ar], dtype=np.float64), 0.0)
            has_any_proxy_j = bool(np.any(e_ar_orig > 1.0e-9))
            if not has_any_proxy_j:
                return base_obs

            pkt_len = SR // 30
            pkt_dur = float(pkt_len) / float(SR)
            # Build causal arrival timeline incrementally so a strike at `te` can ONLY debit
            # packets that have ALREADY arrived (`tk_a <= te`) — never future arrival packets!
            raw_bed_pw_48k = np.zeros(n_samples, dtype=np.float64)
            covered = np.zeros(n_samples, dtype=bool)
            valid_pkts = [
                (float(tk_a), float(ek_a))
                for tk_a, ek_a in zip(t_ar, e_ar_orig)
                if 0.0 <= float(tk_a) < duration_s and float(ek_a) > 0.0
            ]
            pkt_cursor = 0

            def _deposit_up_to(t_limit: float) -> None:
                nonlocal pkt_cursor
                while pkt_cursor < len(valid_pkts) and valid_pkts[pkt_cursor][0] <= t_limit + 1.0e-12:
                    tk_a, ek_a = valid_pkts[pkt_cursor]
                    pkt_cursor += 1
                    s0 = int(math.floor(tk_a * SR))
                    s1 = min(n_samples, s0 + pkt_len)
                    if s1 > s0:
                        covered[s0:s1] = True
                        raw_bed_pw_48k[s0:s1] += ek_a * float(SR) / float(pkt_len)

            def _debit_unemitted_bed(te: float, desired_j: float) -> float:
                """Debit up to desired_j strictly from unemitted work of ALREADY-arrived packets (tk_a <= te)."""
                _deposit_up_to(te)
                s_te = int(math.floor(te * SR))
                s_hi = min(n_samples, s_te + pkt_len)
                if s_te < 0 or s_te >= s_hi:
                    return 0.0
                avail_j = float(np.sum(raw_bed_pw_48k[s_te:s_hi]) / SR)
                if avail_j <= 1.0e-12:
                    return 0.0
                take_j = min(desired_j, avail_j)
                keep_frac = max(0.0, 1.0 - take_j / avail_j)
                raw_bed_pw_48k[s_te:s_hi] *= keep_frac
                return take_j

            arr_events: list[DiscreteStrikeEvent] = [
                ev for ev in base_obs.events if ev.event_role in {"set_down", "water_slap", "dry_chute_grain"}
            ]
            keep_existing = base_obs.granular_submode in {"block_drop", "cup_shake"} and len(base_obs.events) > len(nz_ee)
            if keep_existing:
                arr_events = sorted(base_obs.events, key=lambda e: e.time_s)
                for ev in arr_events:
                    if ev.event_role == "grain" and ev.energy_j > 0.0:
                        _debit_unemitted_bed(ev.time_s, float(ev.energy_j))
            else:
                for i in nz_ee:
                    te = float(t_d[i])
                    if te < 0.0 or te >= duration_s or any(abs(ev.time_s - te) < 1.0e-4 for ev in arr_events):
                        continue
                    desired_j = float(ee_d[i])
                    alloc_j = _debit_unemitted_bed(te, desired_j)
                    if alloc_j > 1.0e-9:
                        arr_events.append(DiscreteStrikeEvent(time_s=te, energy_j=alloc_j, event_role="grain"))
                        continue
                    if float(pw_d[i]) > 1.0e-5 and (pkt_cursor == 0 or te > valid_pkts[pkt_cursor - 1][0] + pkt_dur + 0.05):
                        arr_events.append(DiscreteStrikeEvent(time_s=te, energy_j=desired_j, event_role="grain"))
            # Deposit all remaining arrival packets after the last strike.
            _deposit_up_to(duration_s + 1.0)
            arr_events.sort(key=lambda x: x.time_s)

            bed_pw_48k = _causal_one_pole_lp(raw_bed_pw_48k, 0.010)
            # Preserve the full low-pass tail energy (never truncating at covered end!) while keeping
            # independent driver continuous power outside covered arrival packets.
            if len(base_obs.power_w_48k) == n_samples:
                has_indep = (base_obs.power_w_48k > 1.0e-9) & (~covered)
                base_obs.power_w_48k = np.where(has_indep, base_obs.power_w_48k, bed_pw_48k)
            else:
                base_obs.power_w_48k = bed_pw_48k
            base_obs.events = arr_events
            base_obs.provenance_note = f"{base_obs.primary_material}_arrival_{len(arr_events)}impacts"
            return base_obs

        # E.1: Beads poured into water (strictly causal wet/dry split & arrival-only wet support!)
        if has_water_coupling:
            ev_times = [float(t_d[i]) for i in nz_ee]
            ev_ener = [float(ee_d[i]) for i in nz_ee]
            ev_pw = [float(pw_d[i]) for i in nz_ee]
            # Also include wet proxy arrivals when driver strikes are absent.
            if not ev_times and arr_obs:
                for rec in sorted(arr_obs, key=lambda x: float(x["time_s"])):
                    ta = float(rec["time_s"])
                    ea = float(rec.get("kinetic_arrival_j", 0.0) or 0.0)
                    if 0.0 <= ta < duration_s and ea > 1.0e-8:
                        ev_times.append(ta)
                        ev_ener.append(ea)
                        ev_pw.append(max(ea * 30.0, 1.0e-4))
            ref_e = 3.0e-4  # Fixed physical reference energy (strictly causal: future strikes never alter earlier bubbles!).
            slap_events: list[DiscreteStrikeEvent] = []
            plunge_bubbles: list[tuple[float, float, float]] = []
            for idx_b, (tb, eb, pwb) in enumerate(zip(ev_times, ev_ener, ev_pw)):
                if pwb <= 1.0e-5:
                    if eb > 1.0e-9:
                        slap_events.append(DiscreteStrikeEvent(time_s=tb, energy_j=eb, event_role="dry_chute_grain"))
                    continue
                dt_prev = (tb - ev_times[idx_b - 1]) if idx_b > 0 else 1.0
                entrains_air = (eb >= 0.70 * ref_e) or (dt_prev < 0.085)
                w_bub = 0.58 if entrains_air else 0.0
                w_slap = 1.0 - w_bub
                slap_events.append(DiscreteStrikeEvent(time_s=tb, energy_j=eb * w_slap, event_role="water_slap"))
                if entrains_air and tb + 0.006 < duration_s:
                    jit = 0.85 + 0.32 * (((idx_b * 37) % 11) / 10.0)
                    r_bub = float(np.clip(0.0020 * ((max(eb, 1.0e-6) / ref_e) ** 0.28) * jit, 0.0011, 0.0036))
                    amp_bub = float(np.clip(0.072 * math.sqrt((max(eb, 1.0e-5) * w_bub) / ref_e), 0.024, 0.115))
                    plunge_bubbles.append((tb + 0.006, r_bub, amp_bub))
            plunge_bubbles.sort(key=lambda d: d[0])

            pw_plunge = _causal_one_pole_lp(held_pw_e, 0.048)
            if not np.any(pw_plunge > 1.0e-5) and any(e.event_role == "water_slap" for e in slap_events):
                # Synthesize causal hydrodynamic entry wake from wet arrival energy when driver power is silent.
                raw_wake = np.zeros(n_samples, dtype=np.float64)
                pkt_len = SR // 30
                for ev in slap_events:
                    if ev.event_role == "water_slap":
                        s0 = int(math.floor(ev.time_s * SR))
                        s1 = min(n_samples, s0 + pkt_len)
                        if s1 > s0:
                            raw_wake[s0:s1] += ev.energy_j * float(SR) / float(pkt_len)
                pw_plunge = _causal_one_pole_lp(raw_wake, 0.048)
            submerged_mask = pw_plunge > 1.0e-5
            dp_dt = np.abs(np.diff(pw_plunge, prepend=0.0)) * SR
            flow_mod = np.clip(0.45 + 0.75 * _causal_one_pole_lp(np.clip(dp_dt / 0.30, 0.0, 1.5), 0.04), 0.0, 1.8)
            bub_rate_48k = np.where(submerged_mask, np.clip(42.0 * (pw_plunge / 0.08) ** 0.75, 0.0, 110.0), 0.0)
            p_mat_wp = resolved_particle_mat or "ceramic"
            return observation(
                mechanism_kind="granular_flow",
                granular_submode="water_plunge",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material=p_mat_wp,
                secondary_material="water_coffee",
                power_w_48k=pw_plunge,
                flow_mod_48k=flow_mod,
                bubble_rate_48k=bub_rate_48k,
                submerged_mask_48k=submerged_mask,
                events=slap_events,
                droplet_events=plunge_bubbles,
                provenance_note=f"beads_water_{len(slap_events)}evs_{len(plunge_bubbles)}bubbles",
            )

        # E.2: Heavy solid block dropped into gravel bed (`steel block` + `gravel`)
        if "steel block" in ch_mats_flat or ("gravel" in ch_mats_flat and "block" in scene_keys):
            obs = observation(
                mechanism_kind="granular_flow", granular_submode="block_drop",
                duration_s=duration_s, n_samples=n_samples, seed=seed,
                primary_material=resolved_particle_mat or "mineral_stone", secondary_material="steel",
                power_w_48k=pw_48k, provenance_note="solid_block_into_gravel_bed",
            )
            grain = resolve_si_material(obs.primary_material)
            radius = obs.grain_radius_m or grain.grain_radius_m
            mass = obs.grain_mass_kg or 4.0 * math.pi * grain.density_kg_m3 * (radius ** 3) / 3.0
            footprint = math.prod(obs.specimen_dims_m[:2]) if obs.specimen_dims_m else (
                obs.mass_kg / resolve_si_material(obs.source_body_material or "steel").density_kg_m3
            ) ** (2.0 / 3.0)
            count = max(1, round(footprint / (2.0 * math.sqrt(3.0) * (radius ** 2))))
            rng = np.random.default_rng(seed)
            for index in nz_ee:
                time = float(t_d[index])
                work = float(ee_d[index])
                weights = rng.dirichlet(np.ones(count))
                flight = 2.0 * math.sqrt(2.0 * work / (mass * count)) / 9.81
                delays = np.r_[0.0, np.sort(rng.uniform(0.0, flight, count - 1))]
                for delay, weight in zip(delays, weights):
                    if time + delay < duration_s:
                        obs.events.append(DiscreteStrikeEvent(time + delay, work * weight, event_role="grain"))
            return _apply_arrival_budget(obs)

        # E.3: Granular shake -> pour -> container set-down (`impact` in ch_kinds)
        if "impact" in ch_kinds:
            events = []
            seen_active_pour = False
            for idx_e in nz_ee:
                te = float(t_d[idx_e])
                eb = float(ee_d[idx_e])
                pw_local = float(pw_d[idx_e])
                if pw_local >= 0.05:
                    seen_active_pour = True
                # Causal duration-independent set-down criterion: quiet post-pour container strike.
                is_setdown = seen_active_pour and (pw_local < 0.05) and (eb < 0.02)
                events.append(DiscreteStrikeEvent(time_s=te, energy_j=eb, event_role="set_down" if is_setdown else "grain"))
            return _apply_arrival_budget(observation(
                mechanism_kind="granular_flow",
                granular_submode="shake_pour",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material=resolved_particle_mat or "seed_grain",
                secondary_material="ceramic",
                power_w_48k=pw_48k,
                events=events,
                provenance_note=f"dispersed_seed_pour_{len(events)}grains",
            ))

        # E.4: Enclosed cup grain shake (`cup wall` / `chickpea`)
        if "cup wall" in ch_mats_flat or "chickpea" in ch_mats_flat:
            rng = np.random.default_rng(seed + 505)
            events = []
            for idx_e in nz_ee:
                te = float(t_d[idx_e])
                eb = float(ee_d[idx_e])
                for off in (0.0, float(rng.uniform(0.012, 0.035))):
                    if te + off < duration_s:
                        events.append(DiscreteStrikeEvent(time_s=te + off, energy_j=eb / 2.0, event_role="grain"))
            return _apply_arrival_budget(observation(
                mechanism_kind="granular_flow",
                granular_submode="cup_shake",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material=resolved_particle_mat or "bean_grain",
                secondary_material="ceramic",
                power_w_48k=pw_48k,
                events=events,
                provenance_note="enclosed_cup_grain_shake",
            ))

        # E.5: Ceramic/glass beads poured into dry empty bowl (`sim_bed_count == 0`) vs pre-loaded shallow tray rolling
        if "tray" in ch_mats_flat or "bead" in ch_mats_flat:
            events = [DiscreteStrikeEvent(time_s=float(t_d[i]), energy_j=float(ee_d[i]), event_role="grain") for i in nz_ee]
            if sim_bed_count == 0:
                return _apply_arrival_budget(observation(
                    mechanism_kind="granular_flow",
                    granular_submode="bead_dry_bowl",
                    duration_s=duration_s,
                    n_samples=n_samples,
                    seed=seed,
                    primary_material=resolved_particle_mat or "ceramic",
                    secondary_material="ceramic",
                    power_w_48k=pw_48k,
                    events=events,
                    provenance_note=f"beads_dry_bowl_{len(events)}impacts",
                ))
            return _apply_arrival_budget(observation(
                mechanism_kind="granular_flow",
                granular_submode="tray_roll",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material=resolved_particle_mat or "ceramic",
                secondary_material="hardwood",
                power_w_48k=pw_48k,
                events=events,
                provenance_note="shallow_tray_bead_roll",
            ))

        # E.6: Mineral stone / gravel pour, heap & rake (`stone` in ch_mats_flat)
        if "stone" in ch_mats_flat:
            events = [DiscreteStrikeEvent(time_s=float(t_d[i]), energy_j=float(ee_d[i]), event_role="grain") for i in nz_ee]
            return _apply_arrival_budget(observation(
                mechanism_kind="granular_flow",
                granular_submode="mineral_pour",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material=resolved_particle_mat or "mineral_stone",
                secondary_material="mineral_stone",
                power_w_48k=pw_48k,
                events=events,
                provenance_note=f"mineral_stone_flow_{len(events)}impacts",
            ))

        # E.7: Fine grain funnel trickle (immutable funnel geometry only — never peek at clip-wide impacts!)
        if funnel_head(bodies) is not None:
            events = [DiscreteStrikeEvent(time_s=float(t_d[i]), energy_j=float(ee_d[i]), event_role="grain") for i in nz_ee]
            return _apply_arrival_budget(observation(
                mechanism_kind="granular_flow",
                granular_submode="fine_funnel",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material=resolved_particle_mat or "fine_grain",
                secondary_material="rigid_chute",
                power_w_48k=pw_48k,
                events=events,
                provenance_note="fine_grain_funnel_trickle",
            ))

        # E.8: Dense granular pile scoop — preserve metered joules & continuous shear watts with causal local dt!
        rate_d = np.zeros_like(t_d)
        cur_r = 0.0
        events = []
        for k in range(len(t_d)):
            tk = float(t_d[k])
            dt_k = float(t_d[k] - t_d[k - 1]) if k > 0 and float(t_d[k] - t_d[k - 1]) > 0.0 else (1.0 / 30.0)
            decay_r = math.exp(-dt_k / 0.18)
            has_ev = 1.0 if ee_d[k] > 1.0e-8 else 0.0
            cur_r = cur_r * decay_r + (has_ev / 0.18) * (1.0 - decay_r) * (0.18 / max(dt_k, 1.0e-4))
            rate_d[k] = cur_r
            if ee_d[k] > 1.0e-8 and 0.0 <= tk < duration_s:
                events.append(DiscreteStrikeEvent(time_s=tk, energy_j=float(ee_d[k]), event_role="grain"))

        rate_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_d, rate_d, n_samples), 0.025)
        return _apply_arrival_budget(observation(
            mechanism_kind="granular_flow",
            granular_submode="scoop",
            duration_s=duration_s,
            n_samples=n_samples,
            seed=seed,
            primary_material=resolved_particle_mat or "bean_grain",
            secondary_material="hardwood",
            power_w_48k=pw_48k,
            grain_rate_hz_48k=rate_48k,
            events=events,
            provenance_note=f"dense_pile_shear_vs_sparse_impacts_{len(events)}evs",
        ))

    # =========================================================================
    # BRANCH F: Deformable Continuum, Foams, Shells, Adhesives & Fracture
    # =========================================================================
    if is_deform_or_fracture:
        seed = continuum_seed
        in_win_d = (t_d >= 0.0) & (t_d < duration_s)
        nz_ee = np.flatnonzero(in_win_d & (ee_d > 1.0e-9))

        # Parse & validate trajectory samples BEFORE silence gate so crack/fracture trajectories are never dropped.
        raw_traj = src_json_doc.get("samples") if isinstance(src_json_doc, dict) and isinstance(src_json_doc.get("samples"), list) else None
        valid_traj = [
            s for s in (raw_traj or ())
            if isinstance(s, dict) and isinstance(s.get("state"), dict) and _finite_num(s.get("time_s")) is not None
        ]
        has_traj = len(valid_traj) >= 1
        t_tr = np.asarray([float(s["time_s"]) for s in valid_traj], dtype=np.float64) if has_traj else np.zeros(0, dtype=np.float64)
        st_tr = [s["state"] for s in valid_traj] if has_traj else []
        s0_tr = st_tr[0] if has_traj else {}
        # Global mask applies strictly `no_contact`; `no_cut` is gated only on cutting coordinates so
        # a board sweep with `no_cut=True, no_contact=False, no_sweep_contact=False` retains its sweep work!
        no_c = np.asarray([bool(x.get("no_contact", False)) for x in st_tr], dtype=bool) if has_traj else np.zeros(0, dtype=bool)
        no_cut_tr = np.asarray([bool(x.get("no_cut", False)) for x in st_tr], dtype=bool) if has_traj else np.zeros(0, dtype=bool)

        def _advancing(vals: np.ndarray) -> np.ndarray:
            return np.diff(np.maximum.accumulate(vals), prepend=vals[0])

        has_traj_activity = False
        if has_traj:
            in_win_tr = (t_tr >= 0.0) & (t_tr < duration_s) & (~no_c)
            for k_coord in ("crack_front_m", "fracture", "split_angle_rad", "cut1", "cut2", "cut", "front_m", "opening", "compression", "rolled_front", "travel"):
                if k_coord in s0_tr and np.any(in_win_tr):
                    mask_coord = in_win_tr & (~no_cut_tr) if k_coord in ("cut1", "cut2", "cut") else in_win_tr
                    if np.any(mask_coord):
                        vals_c = np.asarray([float(x.get(k_coord, 0.0) or 0.0) for x in st_tr], dtype=np.float64)
                        if np.any(np.abs(np.diff(vals_c, prepend=vals_c[0]))[mask_coord] > 1.0e-7):
                            has_traj_activity = True
                            break
            if not has_traj_activity and "broken" in s0_tr:
                br_arr = np.asarray([bool(x.get("broken", False)) for x in st_tr], dtype=bool)
                if np.any(br_arr & np.r_[False, ~br_arr[:-1]]):
                    has_traj_activity = True

        has_drv_soft = bool(np.any(in_win_d)) and (
            float(np.max(pw_d[in_win_d])) > 1.0e-8 or float(np.sum(ee_d[in_win_d])) > 1.0e-9
        )
        if not has_drv_soft and not has_traj_activity:
            return observation(mechanism_kind="soft_deform_fracture", duration_s=duration_s, n_samples=n_samples, seed=seed, verified_non_contact=True)

        held_pw_f = _causal_hold_to_48k(t_d, pw_d, n_samples)
        pw_48k = _causal_one_pole_lp(held_pw_f, 0.010)
        pw_48k[held_pw_f <= 0.0] = 0.0
        soft_slip_48k = np.zeros(0, dtype=np.float64)

        # Contact-gated driver power for causal work reservoirs (never integrate work under no_contact=True!).
        if has_traj and np.any(no_c):
            pw_d_contact = pw_d * (_causal_zoh_at(t_tr, (~no_c).astype(np.float64), t_d) > 0.5)
        else:
            pw_d_contact = pw_d

        def release_work(stamp, previous):
            right = np.minimum(np.r_[t_d[1:], duration_s], stamp)
            left = np.maximum(t_d, previous)
            return float(pw_d_contact @ np.maximum(right - left, 0.0))

        def _meter_events(role: str) -> list[DiscreteStrikeEvent]:
            return [
                DiscreteStrikeEvent(time_s=float(t_d[i]), energy_j=float(ee_d[i]), event_role=role)
                for i in nz_ee
            ]

        # Apply universal contact mask & coordinate gating causally when trajectory telemetry is present.
        if has_traj:
            if np.any(no_c):
                pw_48k *= _causal_hold_to_48k(t_tr, (~no_c).astype(np.float64), n_samples)
            if "upper_cloth_x_m" in s0_tr and "lower_cloth_x_m" in s0_tr:
                up = np.asarray([float(x.get("upper_cloth_x_m", 0.0)) for x in st_tr], dtype=np.float64)
                lo = np.asarray([float(x.get("lower_cloth_x_m", 0.0)) for x in st_tr], dtype=np.float64)
                tl = np.asarray([float(x.get("tool_x_m", up[i])) for i, x in enumerate(st_tr)], dtype=np.float64)
                pr = np.clip(np.asarray([float(x.get("pressure_fraction", 1.0)) for x in st_tr], dtype=np.float64), 0.0, 1.0)
                rel_ul = up - lo
                rel_tu = tl - up
                # Prepend initial offset so stationary cloth produces exact zero first-frame rub!
                distance = np.maximum(np.abs(np.diff(rel_ul, prepend=rel_ul[0])),
                                      np.abs(np.diff(rel_tu, prepend=rel_tu[0])))
                dt = np.maximum(np.diff(t_tr, prepend=t_tr[0]), 1./SR)
                act_tr = (distance*pr > 1.e-7) & ~no_c
                soft_slip_48k = _causal_hold_to_48k(t_tr, distance/dt, n_samples)
                pw_48k *= _causal_hold_to_48k(t_tr, act_tr.astype(np.float64), n_samples)
            elif "rolled_front" in s0_tr or "travel" in s0_tr:
                coord_k = "travel" if "travel" in s0_tr else "rolled_front"
                tv = np.asarray([float(x.get(coord_k, 0.0)) for x in st_tr], dtype=np.float64)
                lf = np.asarray([float(x.get("lift", 0.0)) for x in st_tr], dtype=np.float64)
                pr = np.asarray([float(x.get("pressure", 1.0)) for x in st_tr], dtype=np.float64)
                act_tr = (np.abs(np.diff(tv, prepend=tv[0])) > 1.0e-7) & (lf <= 1.0e-5) & (pr > 0.0) & (~no_c)
                pw_48k *= _causal_hold_to_48k(t_tr, act_tr.astype(np.float64), n_samples)
            elif "front_m" in s0_tr:
                fm = np.asarray([float(x.get("front_m", 0.0)) for x in st_tr], dtype=np.float64)
                dfm = _advancing(fm)
                dt_tr = np.maximum(np.diff(t_tr, prepend=t_tr[0] - 1.0 / 30.0), 1.0e-4)
                peel_v = np.where((dfm > 1.0e-7) & (~no_c), dfm / dt_tr, 0.0)
                soft_slip_48k = _causal_hold_to_48k(t_tr, peel_v, n_samples)
                pw_48k *= _causal_hold_to_48k(t_tr, ((dfm > 1.0e-7) & (~no_c)).astype(np.float64), n_samples)

        from .deformation_evidence import cutting_contact, stock_scene, surface_properties
        setup = cfg_doc or (config_document(ev_files["scene_template_config"])
                            if ev_files.get("scene_template_config") else {})
        surface = surface_properties(row, stock_scene(canonical_root, row, src_json_doc), setup, s0_tr)

        def soft_observation(**fields):
            obs = observation(**fields)
            obs.scene_bodies = dict(obs.scene_bodies, deforming_surface=surface)
            return obs

        # F.1: Brittle porcelain shell crush (strictly causal setup predicate & forward chronological reservoir!)
        if ("ceramic" in ch_mats_flat and "press" in ch_mats_flat) or ("fracture" in s0_tr):
            if has_traj and "fracture" in s0_tr:
                # Build chronological queue of metered packets and damage-threshold crossings,
                # reconciling ONLY against already-emitted events and releasing strictly from the
                # contact-gated elastic strain work reservoir (no future lookahead, no 10 uJ floor on zero work!).
                dmg = np.asarray([float(x.get("fracture", 0.0)) for x in st_tr], dtype=np.float64)
                candidates: list[tuple[float, int, float]] = []  # (time_s, kind: 0=meter, 1=dmg, meter_j)
                for i in nz_ee:
                    tm = float(t_d[i])
                    if 0.0 <= tm < duration_s:
                        candidates.append((tm, 0, float(ee_d[i])))
                for thr_f in (0.5, 1.0):
                    cr = np.flatnonzero((dmg >= thr_f) & np.r_[False, dmg[:-1] < thr_f] & (~no_c))
                    for idx_c in cr:
                        tc = float(t_tr[idx_c])
                        if 0.0 <= tc < duration_s:
                            candidates.append((tc, 1, 0.0))
                candidates.sort(key=lambda item: (item[0], item[1]))
                events = []
                reservoir_j = 0.0
                last_t = 0.0
                for tc, kind_c, meter_j in candidates:
                    if tc > last_t:
                        reservoir_j += release_work(tc, last_t)
                        last_t = tc
                    if kind_c == 0:
                        if meter_j > 0.0:
                            events.append(DiscreteStrikeEvent(time_s=tc, energy_j=meter_j, event_role="shard_crack"))
                            reservoir_j = max(0.0, reservoir_j - meter_j)
                    else:
                        # Reconcile strictly against ALREADY-emitted events (e.time_s <= tc).
                        if not any(0.0 <= (tc - e.time_s) < 0.05 for e in events):
                            if reservoir_j > 1.0e-12:
                                events.append(DiscreteStrikeEvent(time_s=tc, energy_j=reservoir_j, event_role="shard_crack"))
                                reservoir_j = 0.0
                # Brittle ceramic press strain work is stored elastically and released causally
                # at damage fracture thresholds; never double-count it as continuous rubbing hiss.
                pw_48k = np.zeros(n_samples, dtype=np.float64)
            else:
                events = _meter_events("shard_crack")
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="porcelain_crush",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="porcelain",
                secondary_material="hardwood",
                power_w_48k=pw_48k,
                events=events,
                provenance_note=f"brittle_porcelain_crush_{len(events)}cracks",
            )

        # F.2: Timber wedge cleave (independent angle gate, causal local burst, single work balance!)
        if "wedge" in ch_mats_flat and "wood" in ch_mats_flat:
            events = _meter_events("wood_cleave")
            if has_traj and "split_angle_rad" in s0_tr:
                ang = np.asarray([float(x.get("split_angle_rad", 0.0)) for x in st_tr], dtype=np.float64)
                dang = _advancing(ang)
                act_ang = (dang > 1.0e-7) & (~no_c)
                pw_48k *= _causal_hold_to_48k(t_tr, act_ang.astype(np.float64), n_samples)
                # As the split opens, the transverse span swept by the
                # crack front advances through groups of bridging wood fibres.
                wood = resolve_si_material("hardwood")
                fragment = surface.get("fragment_dims_m") or specimen_dims or (.034,.078,.119)
                length = max(fragment)
                spacing = math.pi*math.sqrt(2*length*wood.surface_roughness_m*surface["texture_scale"])
                front = length*np.sin(np.clip(ang, 0., math.pi/2))
                bundles = np.floor(np.maximum.accumulate(front)/spacing)
                crossings = np.flatnonzero(np.diff(bundles, prepend=bundles[0]) > 0)
                previous = 0.
                for index in crossings:
                    stamp = float(t_tr[index])
                    if not act_ang[index] or stamp >= duration_s:
                        continue
                    stored = release_work(stamp, previous)/2
                    metered = sum(e.energy_j for e in events if previous < e.time_s <= stamp)
                    if stored > metered:
                        events.append(DiscreteStrikeEvent(stamp, stored-metered, event_role="wood_cleave"))
                    previous = stamp
                pw_48k *= 0.5
                events.sort(key=lambda e: e.time_s)
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="wood_cleave",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="hardwood",
                secondary_material="wood_medium",
                power_w_48k=pw_48k,
                events=events,
                provenance_note="wedge_wood_fiber_cleave",
            )

        if "cell interior" in ch_mats_flat:
            tap_evs = _meter_events("board_tap")
            if has_traj and "cut1" in s0_tr:
                cutting = np.zeros(len(t_tr), dtype=bool)
                # A generic meter packet can mark cell rupture before touchdown.
                # Only a completed descending stroke delivers work to the board.
                meter = tap_evs
                tap_evs = []
                for section, coord in enumerate(("cut1", "cut2")):
                    progress = np.array([state.get(coord, 0.) for state in st_tr])
                    inside, done = cutting_contact(progress, valid_traj, no_cut_tr | no_c, surface, setup, section)
                    cutting |= inside & ~done
                    for idx in np.flatnonzero(done):
                        tt = float(t_tr[idx])
                        if tt < duration_s:
                            energy = sum(e.energy_j for e in meter if abs(e.time_s-tt) < .5/SR)
                            # Work delivered during the final in-flesh descent.
                            engaged = np.flatnonzero(inside[:idx])
                            start = t_tr[engaged[0]] if len(engaged) else t_tr[max(0,idx-1)]
                            energy += release_work(tt, start) * .04
                            tap_evs.append(DiscreteStrikeEvent(tt, energy, event_role="board_tap"))
                pw_48k *= _causal_hold_to_48k(t_tr, cutting.astype(float), n_samples)
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="crisp_fruit_slice",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="crisp_produce",
                secondary_material="hardwood",
                support_length_m=support_length_m,
                power_w_48k=pw_48k,
                events=tap_evs,
                provenance_note="crisp_cellular_produce_slice",
            )

        # F.4: Soft fruit slice -> wooden cutting-board tap -> blade sweep (partition overlapping work!)
        if ("knife" in scene_keys and "board" in scene_keys) or ("soft fruit" in ch_mats_flat):
            tap_evs = _meter_events("board_tap")
            if has_traj and "cut" in s0_tr and "sweep" in s0_tr:
                ct_arr = np.asarray([float(x.get("cut", 0.0)) for x in st_tr], dtype=np.float64)
                sw_arr = np.asarray([float(x.get("sweep", 0.0)) for x in st_tr], dtype=np.float64)
                lf_arr = np.asarray([float(x.get("lift", 0.0)) for x in st_tr], dtype=np.float64)
                no_cut_c = np.asarray([bool(x.get("no_contact", False)) or bool(x.get("no_cut", False)) for x in st_tr], dtype=bool)
                no_sw = np.asarray([bool(x.get("no_sweep_contact", False)) or bool(x.get("no_contact", False)) for x in st_tr], dtype=bool)
                cut_act, touched = cutting_contact(ct_arr, valid_traj, no_cut_c, surface, setup, 0)
                sw_act = (np.abs(np.diff(sw_arr, prepend=sw_arr[0])) > 1.0e-6) & (lf_arr <= 1.0e-5) & (~no_sw)
                cut_m = _causal_hold_to_48k(t_tr, cut_act.astype(np.float64), n_samples) > 0.5
                sw_m = _causal_hold_to_48k(t_tr, sw_act.astype(np.float64), n_samples) > 0.5
                both_m = cut_m & sw_m
                slice_pw = pw_48k * np.where(both_m, 0.5, cut_m.astype(np.float64))
                sweep_pw = pw_48k * np.where(both_m, 0.5, sw_m.astype(np.float64))
                done_ct = np.flatnonzero(touched)
                for idx_t in done_ct:
                    tt = float(t_tr[idx_t])
                    if 0.0 <= tt < duration_s and not any(0. <= tt - e.time_s < 0.08 for e in tap_evs):
                        tap_evs.append(DiscreteStrikeEvent(time_s=tt, energy_j=release_work(tt, t_tr[max(0, idx_t - 1)]), event_role="board_tap"))
                tap_evs.sort(key=lambda e: e.time_s)
                t_tap = tap_evs[0].time_s if tap_evs else duration_s
            else:
                t_tap = tap_evs[0].time_s if tap_evs else duration_s
                k_tap = min(n_samples, max(0, int(math.ceil(t_tap * SR))))
                slice_pw = pw_48k.copy()
                sweep_pw = pw_48k.copy()
                slice_pw[k_tap:] = 0.0
                sweep_pw[:k_tap] = 0.0
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="slice_board_sweep",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="dough_soft",
                secondary_material="hardwood",
                support_length_m=support_length_m,
                power_w_48k=slice_pw,
                aux_power_w_48k=sweep_pw,
                events=tap_evs,
                provenance_note=f"fruit_slice_wood_board_tap@{t_tap:.2f}s_sweep",
            )

        # F.5: Adhesive tape peel (forward metered packets + peel front speed & patch releases!)
        if "adhesive" in ch_mats_flat:
            peel_evs = _meter_events("peel_burst")
            if has_traj and "separated_patches" in s0_tr:
                sp_arr = np.asarray([float(x.get("separated_patches", 0.0) or 0.0) for x in st_tr], dtype=np.float64)
                dsp = _advancing(sp_arr)
                for idx_p in np.flatnonzero((dsp > 0.5) & (~no_c)):
                    tp = float(t_tr[idx_p])
                    if 0.0 <= tp < duration_s and not any(0. <= tp - e.time_s < 0.02 for e in peel_evs):
                        peel_evs.append(DiscreteStrikeEvent(time_s=tp, energy_j=max(release_work(tp, t_tr[max(0, idx_p - 1)]), 1.0e-5), event_role="peel_burst"))
                peel_evs.sort(key=lambda e: e.time_s)
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="adhesive_peel",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="adhesive_tape",
                secondary_material="cardboard",
                power_w_48k=pw_48k,
                slip_speed_48k=soft_slip_48k,
                events=peel_evs,
                provenance_note="psa_adhesive_cavitation_peel",
            )

        if "hooks" in ch_mats_flat or "loops" in ch_mats_flat:
            events = _meter_events("velcro_burst")
            intervals = surface.get("fastener_intervals_m")
            if intervals and "front_m" in s0_tr:
                front = np.asarray([state["front_m"] for state in st_tr])
                previous = np.r_[front[0],front[:-1]]
                engaged = sum(np.maximum(0., np.minimum(front,b)-np.maximum(previous,a))
                              for a,b in intervals)
                fraction = np.divide(engaged,front-previous,out=np.zeros_like(front),where=front>previous)
                pw_48k *= _causal_hold_to_48k(t_tr, fraction, n_samples)
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="velcro_rip",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="velcro_hook_loop",
                secondary_material="fabric",
                power_w_48k=pw_48k,
                slip_speed_48k=soft_slip_48k,
                events=events,
                provenance_note=f"segmented_velcro_hook_rip_{len(events)}bursts",
            )

        # F.6: Braided rope tensile snap (consume `broken` trajectory crossing & stop loading at separation!)
        if "rope" in ch_mats_flat or "braid" in ch_mats_flat:
            events = _meter_events("rope_snap")
            if has_traj and "broken" in s0_tr:
                br_arr = np.asarray([bool(x.get("broken", False)) for x in st_tr], dtype=bool)
                br_hits = np.flatnonzero(br_arr & np.r_[False, ~br_arr[:-1]])
                for idx_b in br_hits:
                    tb = float(t_tr[idx_b])
                    if 0.0 <= tb < duration_s and not any(0. <= tb - e.time_s < 0.05 for e in events):
                        ej = release_work(tb, 0.0)
                        events.append(DiscreteStrikeEvent(time_s=tb, energy_j=max(ej, 1.0e-4), event_role="rope_snap"))
                events.sort(key=lambda e: e.time_s)
            if events:
                k_sn = min(n_samples, max(0, int(math.ceil((events[0].time_s + 0.02) * SR))))
                pw_48k[k_sn:] = 0.0
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="rope_snap",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="braided_rope",
                secondary_material="steel",
                power_w_48k=pw_48k,
                events=events,
                provenance_note="taut_rope_fiber_tensile_snap",
            )

        # F.7: Cardboard crease (forward metered packets!) & Paper tear (process last sample + causal local reconciliation!)
        if "cardboard" in ch_mats_flat:
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="cardboard_score",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="cardboard",
                secondary_material="hardwood",
                power_w_48k=pw_48k,
                events=_meter_events("paper_tear"),
                provenance_note="kraft_cardboard_score_fold",
            )

        if "paper" in ch_mats_flat:
            tear_evs = _meter_events("paper_tear")
            if has_traj and "crack_front_m" in s0_tr:
                cf = np.asarray([float(x.get("crack_front_m", 0.0)) for x in st_tr], dtype=np.float64)
                dcf = _advancing(cf)
                act_cf = (dcf > 1.0e-7) & (~no_c)
                pw_48k *= _causal_hold_to_48k(t_tr, act_cf.astype(np.float64), n_samples)
                if np.any(act_cf):
                    thr_cf = np.maximum(0.30 * np.maximum.accumulate(dcf), 1.0e-5)
                    last_tc = -1.0
                    for k_c in range(1, len(t_tr)):
                        tk_c = float(t_tr[k_c])
                        if 0.0 <= tk_c < duration_s and act_cf[k_c] and dcf[k_c] >= thr_cf[k_c] and dcf[k_c] >= dcf[k_c - 1] and (tk_c - last_tc) > 0.22:
                            if not any(0. <= tk_c - e.time_s < 0.12 for e in tear_evs):
                                stored = .5*release_work(tk_c, max(0.,last_tc))
                                if stored > 0.:
                                    tear_evs.append(DiscreteStrikeEvent(tk_c, stored, event_role="paper_tear"))
                                    last_tc = tk_c
                    tear_evs.sort(key=lambda e: e.time_s)
                    pw_48k *= .5
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="paper_tear",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="paper",
                secondary_material="paper",
                power_w_48k=pw_48k,
                events=tear_evs,
                provenance_note=f"progressive_paper_tear_{len(tear_evs)}bursts",
            )

        # F.8: Wooden folding-fan rib snaps (require wood material so woven straps are NOT shadowed!)
        if "wood" in ch_mats_flat and ("opening" in s0_tr or "rib" in ch_mats_flat or "fan" in ch_mats_flat):
            fan_evs = _meter_events("fan_rib")
            if has_traj and "opening" in s0_tr:
                op_arr = np.asarray([float(x.get("opening", 0.0)) for x in st_tr], dtype=np.float64)
                dop = np.abs(np.diff(op_arr, prepend=op_arr[0]))
                pw_48k = pw_48k * _causal_hold_to_48k(t_tr, ((dop > 1.0e-6) & (~no_c)).astype(np.float64), n_samples)
                last_rib = 0.
                for k_rib in range(1, 13):
                    thr_r = k_rib / 12.0
                    cr_r = np.flatnonzero((op_arr >= thr_r - 1.0e-6) & np.r_[False, op_arr[:-1] < thr_r - 1.0e-6] & (~no_c))
                    for idx_r in cr_r:
                        tr_s = float(t_tr[idx_r])
                        if 0.0 <= tr_s < duration_s and not any(0. <= tr_s - e.time_s < 0.04 for e in fan_evs):
                            energy = release_work(tr_s, last_rib)*.18
                            if energy > 0.:
                                fan_evs.append(DiscreteStrikeEvent(tr_s, energy, event_role="fan_rib"))
                            last_rib = tr_s
                fan_evs.sort(key=lambda e: e.time_s)
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="wood_fan_snap",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="hardwood",
                secondary_material="hardwood",
                power_w_48k=.82*pw_48k,
                events=fan_evs,
                provenance_note=f"wood_fan_rib_snaps_{len(fan_evs)}",
            )

        # F.9: Thin polymer bottle / shell buckling crinkles
        if "thin shell" in ch_mats_flat or (has_traj and "compression" in s0_tr and "jaw_gap" in s0_tr):
            crinkle_evs = _meter_events("polymer_buckle")
            if has_traj and "compression" in s0_tr:
                cp_arr = np.asarray([float(x.get("compression", 0.0)) for x in st_tr], dtype=np.float64)
                dcp = np.abs(np.diff(cp_arr, prepend=cp_arr[0]))
                pw_48k = pw_48k * _causal_hold_to_48k(t_tr, ((dcp > 1.0e-6) & (~no_c)).astype(np.float64), n_samples)
                cum_b = np.cumsum(np.where(~no_c, dcp, 0.0))
                buckle_strain = .11*surface.get("stock_scale", 1.)
                next_thr = buckle_strain
                last_buckle = 0.
                for k_b in range(len(t_tr)):
                    tb_s = float(t_tr[k_b])
                    if tb_s < 0.0 or tb_s >= duration_s:
                        continue
                    while cum_b[k_b] >= next_thr:
                        if not any(0. <= tb_s - e.time_s < 0.03 for e in crinkle_evs):
                            stored = release_work(tb_s, last_buckle)*.18
                            if stored > 0.:
                                crinkle_evs.append(DiscreteStrikeEvent(tb_s, stored, event_role="polymer_buckle"))
                            last_buckle = tb_s
                        next_thr += buckle_strain
                crinkle_evs.sort(key=lambda e: e.time_s)
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="polymer_crinkle",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="thin_polymer_shell",
                secondary_material="thin_polymer_shell",
                power_w_48k=.82*pw_48k,
                events=crinkle_evs,
                provenance_note=f"thin_polymer_shell_buckling_{len(crinkle_evs)}",
            )

        # F.10: Open-cell sponge / cushion compression (respect no_contact & forward metered packets!)
        if "open-cell" in ch_mats_flat:
            coord = next((k for k in ("pressure", "squeeze", "compression") if k in s0_tr), None)
            if coord:
                strain = np.array([state[coord] for state in st_tr])
                dt = np.maximum(np.diff(t_tr, prepend=t_tr[0]), 1./SR)
                rate = abs(np.diff(strain, prepend=strain[0])) / dt
                if coord == "squeeze" and "sphere_diameter_m" in surface and "pad_area_m2" in surface and "jaw_gap" in s0_tr:
                    gap = np.array([state["jaw_gap"] for state in st_tr])
                    # The gap just before load onset includes the finger
                    # offsets. Each pad indents by half the subsequent closure.
                    entering = (strain > 0) & (np.r_[0., strain[:-1]] <= 0)
                    last = np.maximum.accumulate(np.where(entering, np.maximum(np.arange(len(gap))-1, 0), 0))
                    diameter = surface["sphere_diameter_m"]
                    depth = np.clip((gap[last]-gap)/2, 0., diameter/2)
                    # dV/dh of a spherical cap is its current section area.
                    area = np.minimum(surface["pad_area_m2"], math.pi*depth*(diameter-depth))
                    rate *= area/surface["pad_area_m2"]
                soft_slip_48k = _causal_hold_to_48k(t_tr, rate, n_samples)
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="open_cell_foam",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="open_cell_foam",
                secondary_material="hardwood",
                power_w_48k=pw_48k,
                flow_mod_48k=soft_slip_48k,
                provenance_note="quiet_viscoelastic_foam_compression",
            )

        # F.11: Elastic yarn stretch & twist (forward metered packets!)
        if "yarn" in ch_mats_flat:
            angular_speed = np.empty(0)
            if has_traj and all("rotation" in sample and "contact" in sample for sample in valid_traj):
                pos = np.asarray([sample["contact"] for sample in valid_traj])
                rot = np.asarray([sample["rotation"] for sample in valid_traj])
                dt = np.maximum(np.diff(t_tr, prepend=t_tr[0]), 1./SR)
                axial = np.linalg.norm(np.diff(pos, axis=0, prepend=pos[:1]), axis=1)/dt
                # Frobenius distance of successive rotation matrices = 2 sqrt(2) sin(theta/2).
                chord = np.linalg.norm(np.diff(rot, axis=0, prepend=rot[:1]), axis=(1,2))
                omega = 2*np.arcsin(np.minimum(1., chord/math.sqrt(8.)))/dt
                angular_speed = _causal_hold_to_48k(t_tr, omega, n_samples)
                radius = min(specimen_dims or (.04,))/2
                soft_slip_48k = _causal_hold_to_48k(t_tr, np.hypot(axial,radius*omega), n_samples)
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode="yarn_creak",
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="braided_rope",
                secondary_material="fabric",
                power_w_48k=pw_48k,
                slip_speed_48k=soft_slip_48k,
                angular_speed_48k=angular_speed,
                events=_meter_events("yarn_snap"),
                provenance_note="taut_yarn_fiber_micro_creak",
            )

        # F.12: Woven cloth rub, smooth rod drape, fold & strap snap (now reachable & strictly causal!)
        if "fabric" in ch_mats_flat or "woven" in ch_mats_flat or "sheet_clamp_left" in scene_keys:
            f_sub = "fabric_drape" if "cylinder" in ch_mats_flat else ("fabric_fold" if "fold" in ch_mats_flat else "fabric_rub")
            evs_f = _meter_events("strap_snap")
            if has_traj and "opening" in s0_tr:
                op = np.asarray([float(x.get("opening", 0.0)) for x in st_tr], dtype=np.float64)
                dop = np.where(~no_c, _advancing(op), 0.0)
                last_s_t = -1.0
                for k_o in range(1, len(t_tr)):
                    to = float(t_tr[k_o])
                    if 0.0 <= to < duration_s and dop[k_o] > 0.010 and (to - last_s_t) > 0.25:
                        if not any(0. <= to - e.time_s < 0.08 for e in evs_f):
                            evs_f.append(DiscreteStrikeEvent(time_s=to, energy_j=0.0011, event_role="strap_snap"))
                            last_s_t = to
                evs_f.sort(key=lambda e: e.time_s)
            return soft_observation(
                mechanism_kind="soft_deform_fracture",
                soft_submode=f_sub,
                duration_s=duration_s,
                n_samples=n_samples,
                seed=seed,
                primary_material="fabric",
                secondary_material="fabric",
                power_w_48k=pw_48k,
                slip_speed_48k=soft_slip_48k,
                events=evs_f,
                provenance_note=f"woven_{f_sub}",
            )

        # F.13: Viscoelastic dough roller flatten vs generic deforming material (preserve authored material & packets!)
        is_dough = "dough" in ch_mats_flat or "roller" in ch_mats_flat or (has_traj and "rolled_front" in s0_tr)
        if is_dough:
            p_soft, s_soft, sub_soft = "dough_soft", "wood_medium", "dough_roll"
        else:
            p_cand = next((material_name(m) for _, ms in gen_chs for m in ms if material_name(m)), None)
            p_soft = p_cand or "dough_soft"
            s_soft = "wood_medium"
            sub_soft = "dough_roll"
        return soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode=sub_soft,
            duration_s=duration_s,
            n_samples=n_samples,
            seed=seed,
            primary_material=p_soft,
            secondary_material=s_soft,
            power_w_48k=pw_48k,
            events=_meter_events("soft_impact"),
            provenance_note="viscoelastic_dough_roller_flatten" if is_dough else f"deform_{p_soft}",
        )

    # =========================================================================
    # BRANCH G: Free-Surface Liquid Pours, Fills, Drops, Slaps, Slosh, Stir & Viscous Lift
    # =========================================================================
    seed = continuum_seed
    in_win_d = (t_d >= 0.0) & (t_d < duration_s)

    def _causal_zoh_fl(t_src: np.ndarray, v_src: np.ndarray, t_q: np.ndarray, pre_val: float = 0.0) -> np.ndarray:
        if len(t_src) == 0 or len(t_q) == 0:
            return np.full(len(t_q), pre_val, dtype=np.float64)
        idx = np.searchsorted(t_src, t_q, side="right") - 1
        out = v_src[np.clip(idx, 0, len(v_src) - 1)].astype(np.float64, copy=True)
        out[idx < 0] = pre_val
        return out

    def _causal_lp_from_init(x_48k: np.ndarray, tau_s: float, init_val: float) -> np.ndarray:
        if len(x_48k) == 0 or tau_s <= 0.0:
            return x_48k.copy()
        return init_val + _causal_one_pole_lp(x_48k - init_val, tau_s)

    fluid_name = hints.get("liquid") or "clear_water"
    if fluid_name == "water_coffee":
        fluid_name = "clear_water"
    hints = dict(hints, liquid=fluid_name) if hints.get("liquid") else hints
    visc_cst = resolve_si_material(fluid_name).viscosity_cst
    has_explicit_visc = False
    # Preserve row-level video SHA when driver NPZ does not repeat it (fixes M2b-10!).
    vid_sha_fl = str(drv["video_sha256"].item()) if "video_sha256" in drv.files else vid_sha
    aud_sha = str(drv["audit_source_sha256"].item()) if "audit_source_sha256" in drv.files else ""
    drv_prov = str(drv["provenance"].item()) if "provenance" in drv.files else ""
    sf_idx = int(drv["source_start_frame"].item()) if "source_start_frame" in drv.files else -1
    ef_idx = int(drv["source_end_frame"].item()) if "source_end_frame" in drv.files else -1
    fl_trace = _lookup_fluid_sim_trace(canonical_root, vid_sha_fl, src_sha, aud_sha, drv_extra_meta)
    af_used: list[dict[str, Any]] = []
    mf_used: list[dict[str, Any]] = []
    fl_strict: dict[str, Any] = {}
    fl_poses: dict[str, Any] = {}
    cropped_trace = False
    if isinstance(fl_trace, dict):
        af_all = fl_trace.get("audit_frames") if isinstance(fl_trace.get("audit_frames"), list) else []
        if af_all:
            if 0 <= sf_idx < ef_idx <= len(af_all):
                af_used = af_all[sf_idx:ef_idx]
                cropped_trace = sf_idx > 0
            else:
                af_used = af_all
            if isinstance(af_used[0].get("strict"), dict):
                fl_strict = af_used[0]["strict"]
        mf_all = fl_trace.get("motion_frames") if isinstance(fl_trace.get("motion_frames"), list) else []
        if mf_all:
            if 0 <= sf_idx < ef_idx <= len(mf_all):
                mf_used = mf_all[sf_idx:ef_idx]
            else:
                mf_used = mf_all
            if mf_used and isinstance(mf_used[0].get("poses"), dict):
                fl_poses = mf_used[0]["poses"]
        cf_d = fl_trace.get("cf_design", {}) if isinstance(fl_trace.get("cf_design"), dict) else {}
        kv_tr = _finite_num(cf_d.get("kinematic_viscosity_m2_s"))
        if kv_tr is not None and kv_tr > 0.0:
            visc_val = kv_tr * 1.0e6
            if not math.isfinite(visc_val):
                raise ValueError(f"Overflow converting kinematic_viscosity_m2_s={kv_tr!r} to cSt")
            visc_cst = visc_val
            has_explicit_visc = True

    vid_p = Path(row.get("paired_mp4_path") or row.get("video", ""))
    meta_p = vid_p.parent / "Meta.json" if str(vid_p) else Path("/nonexistent_meta.json")
    mj_doc: dict[str, Any] = {}
    mj_recs: list[dict[str, Any]] = []
    if isinstance(row.get("audit_frames"), list) and row["audit_frames"] and not af_used:
        af_used = row["audit_frames"]
        if isinstance(af_used[0].get("strict"), dict):
            fl_strict = af_used[0]["strict"]
    is_liquid_lift = "carried_saucer" in fl_strict or immersed_body == "dish" or cfg_doc.get("surface_interaction") == "lift"
    is_fill = hints.get("funnel", False) or ("funnel" in fl_strict) or (funnel_head(bodies) is not None)
    cg: dict[str, Any] = {}
    if meta_p.is_file():
        mj_doc = json.loads(meta_p.read_text(encoding="utf-8"))
        if isinstance(mj_doc.get("records"), list):
            mj_recs = mj_doc["records"]
        cg = mj_doc.get("condition_geometry", {}) if isinstance(mj_doc.get("condition_geometry"), dict) else {}
        cd = mj_doc.get("condition_design", {}) if isinstance(mj_doc.get("condition_design"), dict) else {}
        if not has_explicit_visc:
            for cand_kv in (
                cg.get("kinematic_viscosity_m2_s"),
                (cg.get("design", {}) if isinstance(cg.get("design"), dict) else {}).get("kinematic_viscosity_m2_s"),
                cd.get("kinematic_viscosity_m2_s"),
            ):
                kv = _finite_num(cand_kv)
                if kv is not None and kv > 0.0:
                    visc_val = kv * 1.0e6
                    if not math.isfinite(visc_val):
                        raise ValueError(f"Overflow converting kinematic_viscosity_m2_s={kv!r} to cSt")
                    visc_cst = visc_val
                    has_explicit_visc = True
                    break
        # Only use Meta.json task hints when physical topology (`fl_strict`) did not specify one.
        if not fl_strict:
            task_tag = (str(cg.get("task", "")) + " " + str(mj_doc.get("task", ""))).lower()
            if "lift" in task_tag:
                is_liquid_lift = True
            if "fill" in task_tag:
                is_fill = True

    # Pre-extract strictly prefix-causal 3D receiver arrival flow rate `q_in_d` and poured liquid volume `liq_vol_m3`
    has_rec_trace = False
    f_rec_mono_d = np.zeros_like(t_d, dtype=np.float64)
    q_in_d = np.zeros_like(t_d, dtype=np.float64)
    f_src_d = np.ones_like(t_d, dtype=np.float64)
    oc_d = np.zeros_like(t_d, dtype=np.float64)
    liq_vol_m3 = 2.2e-4
    if isinstance(fl_trace, dict) and _finite_num(fl_trace.get("mass_kg")) is not None and float(fl_trace["mass_kg"]) > 0.0:
        liq_vol_m3 = float(fl_trace["mass_kg"]) / resolve_si_material(hints.get("liquid") or "water").density_kg_m3
    elif isinstance(fl_trace, dict) and _finite_num(fl_trace.get("volume_m3")) is not None and float(fl_trace["volume_m3"]) > 0.0:
        liq_vol_m3 = float(fl_trace["volume_m3"])
    elif len(mj_recs) > 0 and _finite_num(mj_recs[0].get("volume_m3")) is not None and float(mj_recs[0]["volume_m3"]) > 0.0:
        liq_vol_m3 = float(mj_recs[0]["volume_m3"])

    rc_fluid_meta: dict[str, Any] = {}
    if isinstance(src_json_doc, dict) and isinstance(src_json_doc.get("fixture_water_surface"), dict):
        rc_tmp = src_json_doc["fixture_water_surface"].get("reference_check", {})
        if isinstance(rc_tmp, dict):
            if isinstance(rc_tmp.get("fluid"), dict):
                rc_fluid_meta = rc_tmp["fluid"]
                if _finite_num(rc_fluid_meta.get("volume_m3")) is not None and float(rc_fluid_meta["volume_m3"]) > 0.0:
                    liq_vol_m3 = float(rc_fluid_meta["volume_m3"])
            elif rc_tmp.get("particles") and rc_tmp.get("spacing_m"):
                liq_vol_m3 = float(rc_tmp["particles"]) * (float(rc_tmp["spacing_m"]) ** 3)
    if not has_explicit_visc:
        sources = [rc_fluid_meta, drv_extra_meta, row, fl_trace, src_json_doc, mj_doc, cfg_doc]
        for src in list(sources):
            if isinstance(src, dict):
                sources.extend(src.get(k) for k in ("simulation", "fluid", "cf_design", "condition_design"))
        if mj_doc:
            sources.extend((cg, cg.get("design")))
        calibrated = fluid_viscosity_from_metadata(*sources)
        if calibrated is not None and math.isfinite(calibrated) and calibrated > 0.0:
            visc_cst, has_explicit_visc = float(calibrated), True
    for lv_cand in (drv_extra_meta.get("liquid_volume_m3"), row.get("liquid_volume_m3")):
        lv_f = _finite_num(lv_cand)
        if lv_f is not None and lv_f > 0.0:
            liq_vol_m3 = lv_f

    if af_used and "source" in fl_strict and "receiver" in fl_strict:
        decl_rec0 = 0.0
        for dr_cand in (drv_extra_meta.get("initial_received_fraction"), row.get("initial_received_fraction")):
            dr_f = _finite_num(dr_cand)
            if dr_f is not None and 0.0 <= dr_f <= 1.0:
                decl_rec0 = dr_f
        decl_src0 = float(np.clip(1.0 - decl_rec0, 0.0, 1.0))
        for ds_cand in (drv_extra_meta.get("source_initial_fraction"), row.get("source_initial_fraction")):
            ds_f = _finite_num(ds_cand)
            if ds_f is not None and 0.0 <= ds_f <= 1.0:
                decl_src0 = ds_f

        tf_af = np.array([
            float(f.get("time_s")) if _finite_num(f.get("time_s")) is not None else i * (1.0 / 30.0)
            for i, f in enumerate(af_used)
        ], dtype=np.float64)
        # Align cropped source traces onto the clip-local driver clock origin!
        if cropped_trace and len(tf_af) > 0 and float(tf_af[0]) > float(t_d[0]) + 1.0e-3:
            tf_af = tf_af - float(tf_af[0]) + float(t_d[0])
        f_rec_af = np.clip(np.nan_to_num(np.array([float(f.get("strict", {}).get("receiver", 0.0) or 0.0) for f in af_used], dtype=np.float64), nan=0.0), 0.0, 1.0)
        f_src_af = np.clip(np.nan_to_num(np.array([float(f.get("strict", {}).get("source", 0.0) or 0.0) for f in af_used], dtype=np.float64), nan=0.0), 0.0, 1.0)
        oc_af = np.clip(np.nan_to_num(np.array([float(f.get("strict", {}).get("outside_containers_fraction", 0.0) or 0.0) for f in af_used], dtype=np.float64), nan=0.0), 0.0, 1.0)
        # Strictly causal local elapsed dt & per-sample one-pole smoothing (never reading future tf_af[1] at k=0!).
        q_in_af = np.zeros(len(tf_af), dtype=np.float64)
        f_rec_mono_af = np.zeros(len(tf_af), dtype=np.float64)
        cur_max_r = decl_rec0
        cur_q = 0.0
        for k_a in range(len(tf_af)):
            cur_max_r = max(cur_max_r, float(f_rec_af[k_a]))
            f_rec_mono_af[k_a] = cur_max_r
            if k_a == 0:
                dt_k = max(float(tf_af[0] - t_d[0]), 1.0 / 30.0)
                df_k = max(float(f_rec_mono_af[0]) - decl_rec0, 0.0) if float(tf_af[0]) > float(t_d[0]) + 1.0e-5 else 0.0
            else:
                dt_k = max(float(tf_af[k_a] - tf_af[k_a - 1]), 1.0e-3)
                df_k = max(float(f_rec_mono_af[k_a] - f_rec_mono_af[k_a - 1]), 0.0)
            dq_k = df_k / dt_k
            alpha_k = float(np.clip(dt_k / (dt_k + 0.0272727), 0.25, 0.92))
            cur_q = (1.0 - alpha_k) * cur_q + alpha_k * dq_k
            q_in_af[k_a] = cur_q

        # Strictly causal lookup (no +1e-9 early admission!).
        f_rec_mono_d = _causal_zoh_fl(tf_af, f_rec_mono_af, t_d, pre_val=decl_rec0)
        f_src_d = _causal_zoh_fl(tf_af, f_src_af, t_d, pre_val=decl_src0)
        oc_d = _causal_zoh_fl(tf_af, oc_af, t_d, pre_val=0.0)
        q_in_d = _causal_zoh_fl(tf_af, q_in_af, t_d, pre_val=0.0)
        has_rec_trace = True
    elif isinstance(src_json_doc, dict) and isinstance(src_json_doc.get("fixture_water_surface"), dict):
        rc_doc = src_json_doc["fixture_water_surface"].get("reference_check", {})
        recs = rc_doc.get("records", []) if isinstance(rc_doc, dict) else []
        if isinstance(recs, list) and len(recs) >= 2:
            fr0 = int(src_json_doc.get("first_row", 0) or 0)
            if len(recs) >= len(t_d):
                recs_clip = recs if len(recs) == len(t_d) else (recs[fr0 : fr0 + len(t_d)] if fr0 + len(t_d) <= len(recs) else recs[-len(t_d) :])
                t_rc = t_d
            else:
                recs_clip = recs
                t_rc = np.array([
                    float(r["time_s"]) if _finite_num(r.get("time_s")) is not None else i * (1.0 / 30.0)
                    for i, r in enumerate(recs_clip)
                ], dtype=np.float64)
            f_rec_raw = np.clip(np.nan_to_num(np.array([float(r.get("received_fraction", 0.0) or 0.0) for r in recs_clip], dtype=np.float64), nan=0.0), 0.0, 1.0)
            f_src_rc = np.clip(np.nan_to_num(np.array([float(r.get("retained_fraction", 1.0) or 0.0) for r in recs_clip], dtype=np.float64), nan=0.0), 0.0, 1.0)
            oc_rc = np.clip(1.0 - f_rec_raw - f_src_rc, 0.0, 1.0)
            f_rec_mono_rc = np.maximum.accumulate(f_rec_raw)
            dt_rc = np.maximum(np.diff(t_rc, prepend=float(t_rc[0]) - 1.0 / 30.0), 1.0e-3)
            q_in_rc = lfilter([0.55], [1.0, -0.45], np.maximum(np.diff(f_rec_mono_rc, prepend=f_rec_mono_rc[0]), 0.0) / dt_rc)
            if len(t_rc) == len(t_d) and np.allclose(t_rc, t_d):
                f_rec_mono_d, f_src_d, oc_d, q_in_d = f_rec_mono_rc, f_src_rc, oc_rc, q_in_rc
            else:
                f_rec_mono_d = _causal_zoh_fl(t_rc, f_rec_mono_rc, t_d, pre_val=0.0)
                f_src_d = _causal_zoh_fl(t_rc, f_src_rc, t_d, pre_val=1.0)
                oc_d = _causal_zoh_fl(t_rc, oc_rc, t_d, pre_val=0.0)
                q_in_d = _causal_zoh_fl(t_rc, q_in_rc, t_d, pre_val=0.0)
            has_rec_trace = True

    has_win_pw = bool(np.any(in_win_d)) and float(np.max(pw_d[in_win_d])) > 1.0e-8
    has_win_ee = bool(np.any(in_win_d)) and float(np.sum(ee_d[in_win_d])) > 1.0e-8
    has_win_q = has_rec_trace and bool(np.any(in_win_d)) and float(np.max(q_in_d[in_win_d])) > 1.0e-5
    if not ch_kinds and not has_win_pw and not has_win_ee and not has_rec_trace:
        kind = "soft_deform_fracture" if any(k.startswith("piece_") for k in scene_keys) else "silent_contact"
        return observation(kind, duration_s, n_samples, seed, verified_non_contact=True)
    if not has_win_pw and not has_win_ee and not has_win_q:
        return observation(
            mechanism_kind="fluid_basin_stir",
            duration_s=duration_s,
            n_samples=n_samples,
            seed=seed,
            verified_non_contact=True,
            primary_material="water_coffee",
            secondary_material="ceramic",
            provenance_note="verified_aerial_non_contact",
        )

    is_wall_stir = "wall_stir_cycles" in cfg_doc
    is_vessel_pour = (
        (("source" in fl_strict and "receiver" in fl_strict) and not is_fill)
        or (has_rec_trace and not is_fill)
        or ("pour_angle_sign" in cfg_doc and fl_trace is None)
        or ("pbf_records:" in drv_prov)
        or ("receiver cavity" in ch_mats_flat)
    )
    is_slosh = ("source" in fl_strict and "receiver" not in fl_strict and "SourceMotion" in fl_poses) or (
        "source" in fl_strict and "receiver" not in fl_strict and "carried_saucer" not in fl_strict and not has_win_ee
    )

    if immersed_body or basin_impact or is_wall_stir:
        is_vessel_pour = is_slosh = False
    elif "cup_receiver" in hints and not fl_strict and not has_rec_trace:
        is_slosh = not hints["cup_receiver"]
        is_vessel_pour = hints["cup_receiver"]
    nz_ee = np.flatnonzero(in_win_d & (ee_d > 1.0e-8))

    # G.1: Dish / saucer lift & aerial film drain (strictly causal hold, unified breach gate, preserves impact events!)
    if is_liquid_lift:
        lift_visc = visc_cst
        emerge_d = np.ones_like(pw_d, dtype=np.float64)
        lift_evs = [
            DiscreteStrikeEvent(time_s=float(t_d[i]), energy_j=float(ee_d[i]), event_role="water_slap")
            for i in nz_ee
        ]
        if af_used and "carried_saucer" in fl_strict:
            oc_lift = np.nan_to_num(np.array([float(f.get("strict", {}).get("outside_containers_fraction", 0.0) or 0.0) for f in af_used], dtype=np.float64), nan=0.0)
            cs_lift = np.nan_to_num(np.array([float(f.get("strict", {}).get("carried_saucer", 0.0) or 0.0) for f in af_used], dtype=np.float64), nan=0.0)
            tf_af = np.array([
                float(f.get("time_s")) if _finite_num(f.get("time_s")) is not None else i * (1.0 / 30.0)
                for i, f in enumerate(af_used)
            ], dtype=np.float64)
            if cropped_trace and len(tf_af) > 0 and float(tf_af[0]) > float(t_d[0]) + 1.0e-3:
                tf_af = tf_af - float(tf_af[0]) + float(t_d[0])
            # Unified breach criterion matching emergence ramp (0.0005 / 0.015).
            breach_sig = np.maximum(np.clip((oc_lift - 0.0005) / 0.0025, 0.0, 1.0), np.clip((cs_lift - 0.015) / 0.045, 0.0, 1.0))
            if float(np.max(breach_sig)) <= 0.0 and not lift_evs:
                return observation(
                    mechanism_kind="fluid_basin_stir",
                    fluid_submode="viscous_lift",
                    duration_s=duration_s,
                    n_samples=n_samples,
                    seed=seed,
                    verified_non_contact=True,
                    primary_material="water_coffee",
                    secondary_material="ceramic",
                    viscosity_cst=visc_cst,
                    provenance_note="submerged_non_breach_silent",
                )
            emerge_d = _causal_zoh_fl(tf_af, breach_sig, t_d, pre_val=0.0)
        elif len(mj_recs) >= 2 and isinstance(mj_recs[0].get("bounds_m"), list):
            z_top = np.array([float(r["bounds_m"][1][2]) for r in mj_recs], dtype=np.float64)
            t_mr = np.array([
                float(r["time_s"]) if _finite_num(r.get("time_s")) is not None else i * (1.0 / 30.0)
                for i, r in enumerate(mj_recs)
            ], dtype=np.float64)
            z_bath0 = float(z_top[0])
            emerge_d = _causal_zoh_fl(t_mr, np.clip((z_top - (z_bath0 + 0.008)) / 0.012, 0.0, 1.0), t_d, pre_val=0.0)

        pw_lift_d = np.minimum(pw_d, 0.22) * emerge_d
        raw_pw_48k = _causal_hold_to_48k(t_d, pw_lift_d, n_samples)
        pw_48k = _causal_one_pole_lp(raw_pw_48k, 0.055 if lift_visc < 25.0 else 0.095)
        pw_48k[raw_pw_48k <= 0.0] = 0.0
        submerged_mask = pw_48k > 1.0e-5
        flow_mod = np.where(submerged_mask, 0.65 if lift_visc < 25.0 else 0.42, 0.0)
        bub_rate_48k = np.where(submerged_mask & (lift_visc < 25.0), np.clip(18.0 * (pw_48k / 0.12), 0.0, 28.0), 0.0)
        return observation(
            mechanism_kind="fluid_basin_stir",
            fluid_submode="viscous_lift",
            duration_s=duration_s,
            n_samples=n_samples,
            seed=seed,
            primary_material="heavy_oil" if lift_visc >= 50.0 else ("viscous_liquid" if lift_visc >= 12.0 else "water_coffee"),
            secondary_material="ceramic",
            viscosity_cst=lift_visc,
            power_w_48k=pw_48k,
            flow_mod_48k=flow_mod,
            bubble_rate_48k=bub_rate_48k,
            submerged_mask_48k=submerged_mask,
            events=lift_evs,
            provenance_note=f"viscous_film_lift_drain_{lift_visc:.0f}cSt",
        )

    # Dry empty-basin / empty-cup impact (decided strictly from immutable setup schema, never future power!)
    has_wet_surface = bool("fluid" in ch_kinds or "liquid" in ch_mats_flat or fl_strict)
    if (not has_wet_surface) and len(nz_ee) > 0 and not has_win_q:
        dry_evs = [DiscreteStrikeEvent(time_s=float(t_d[i]), energy_j=float(ee_d[i]), event_role="set_down") for i in nz_ee]
        floor_dims = bodies.get("support", {}).get("floor_dims_m") or receiver_floor_dims(
            cfg_doc.get("scene", {}).get("support", {}).get("spawn", {})
        )
        return observation(
            mechanism_kind="solid_block_slide_impact",
            primary_shape="solid_block",
            secondary_shape="flat_plate" if floor_dims else "thin_bowl_shell",
            secondary_dims_m=floor_dims,
            secondary_geometry_basis="collider_floor" if floor_dims else "inferred_basin",
            target_mass_kg=None,
            primary_dims_m=specimen_dims,
            mass_kg=mass_kg,
            secondary_is_static=True,
            support_boundary_b="fixed_static",
            secondary_radius_m=vessel_r_m,
            duration_s=duration_s,
            n_samples=n_samples,
            seed=seed,
            primary_material="steel",
            secondary_material="steel" if "steel basin" in ch_mats_flat else "ceramic",
            power_w_48k=np.zeros(n_samples, dtype=np.float64),
            flow_mod_48k=np.zeros(n_samples, dtype=np.float64),
            bubble_rate_48k=np.zeros(n_samples, dtype=np.float64),
            submerged_mask_48k=np.zeros(n_samples, dtype=bool),
            events=dry_evs,
            provenance_note="dry_empty_vessel_impact_only",
        )

    # Distinguish 3D solid kinematics causally from immutable initial world-oriented geometry (t=0) and causal pre-impact prefix:
    # - slender vertical rod (world dz > 2*max(dx,dy)) -> stirrer (always stays stir, never object_drop or shake_pour)
    # - flat wide horizontal paddle (world dz < 0.45*min(dx,dy)) -> surface_slap from t=0 (invariant to future impacts!)
    # - compact bluff body or unknown dims -> causal pre-impact motion strictly using poses with t_mf <= t_ev0
    spec_d_fl = specimen_dims or bodies.get("specimen", {}).get("dims_m")
    world_d_fl = spec_d_fl
    if spec_d_fl and len(spec_d_fl) == 3 and mf_used:
        for m0 in mf_used:
            p0 = m0.get("poses", {}).get("Interaction solid") if isinstance(m0, dict) and isinstance(m0.get("poses"), dict) else None
            if p0 is not None:
                arr0 = np.asarray(p0, dtype=np.float64)
                if arr0.ndim == 2 and arr0.shape[0] >= 3 and arr0.shape[1] >= 3:
                    rot0 = arr0[:3, :3]
                    if np.all(np.isfinite(rot0)) and np.linalg.norm(rot0) > 1.0e-6:
                        proj = np.abs(rot0) @ np.asarray(spec_d_fl, dtype=np.float64)
                        if np.all(proj > 0.0):
                            world_d_fl = (float(proj[0]), float(proj[1]), float(proj[2]))
                break
    is_rod_stirrer = bool(world_d_fl and len(world_d_fl) == 3 and world_d_fl[2] > 2.0 * max(world_d_fl[0], world_d_fl[1]))
    is_flat_paddle = bool(world_d_fl and len(world_d_fl) == 3 and world_d_fl[2] < 0.45 * min(world_d_fl[0], world_d_fl[1]))
    # A blade and a spoon may share the same collision box. The authored
    # physical object resolves that ambiguity before classifying its motion.
    if immersed_body in {"spoon", "spatula"}:
        is_rod_stirrer, is_flat_paddle = True, False
    elif immersed_body == "turner" or cfg_doc.get("surface_interaction") == "slap":
        is_rod_stirrer, is_flat_paddle = False, True
    elif immersed_body == "egg":
        is_rod_stirrer, is_flat_paddle = False, False
    has_solid_arrival = (len(nz_ee) > 0) and ("Interaction solid" in fl_poses) and (not is_wall_stir)
    is_horizontal_stir = is_rod_stirrer and (not is_wall_stir) and (not is_vessel_pour) and (not is_fill) and (not is_slosh)
    is_free_fall_drop = basin_impact and not (is_wall_stir or is_rod_stirrer or is_flat_paddle)
    is_paddle_slap = is_flat_paddle and (not is_wall_stir) and (not is_vessel_pour) and (not is_fill) and (not is_slosh)
    is_generic_liquid_impact = False
    if len(nz_ee) > 0 and (not is_wall_stir) and (not is_vessel_pour) and (not is_fill) and (not is_slosh):
        if is_rod_stirrer:
            is_horizontal_stir = True
        elif is_flat_paddle:
            is_paddle_slap = True
        elif not is_free_fall_drop and has_solid_arrival and mf_used:
            t_ev0 = float(t_d[nz_ee[0]])
            # Collect ONLY poses at or before t_ev0 (strict causal prefix — future poses never alter impact routing!).
            t_mf0_raw: float | None = None
            pre_xyz = []
            for idx_m, m in enumerate(mf_used):
                p_raw = m.get("poses", {}).get("Interaction solid") if isinstance(m, dict) and isinstance(m.get("poses"), dict) else None
                if p_raw is None:
                    continue
                arr_p = np.asarray(p_raw, dtype=np.float64)
                if not (arr_p.ndim == 2 and arr_p.shape[0] >= 3 and arr_p.shape[1] >= 4):
                    continue
                tm_raw = float(m["time_s"]) if _finite_num(m.get("time_s")) is not None else idx_m * (1.0 / 30.0)
                if t_mf0_raw is None:
                    t_mf0_raw = tm_raw
                tm = (tm_raw - t_mf0_raw + float(t_d[0])) if (cropped_trace and t_mf0_raw > float(t_d[0]) + 1.0e-3) else tm_raw
                if tm <= t_ev0 + 1.0e-9:
                    pre_xyz.append(arr_p[:3, 3])
            if len(pre_xyz) >= 2:
                xyz_pre = np.asarray(pre_xyz, dtype=np.float64)
                i_ev0 = len(xyz_pre) - 1
                pre_lo = max(0, i_ev0 - 6)
                pre_dz = float(xyz_pre[i_ev0, 2] - xyz_pre[pre_lo, 2])
                pre_xy = float(math.hypot(float(np.ptp(xyz_pre[pre_lo : i_ev0 + 1, 0])), float(np.ptp(xyz_pre[pre_lo : i_ev0 + 1, 1]))))
                if pre_xy > 0.028:
                    is_horizontal_stir = True
                elif pre_dz < -0.015:
                    is_free_fall_drop = True
                else:
                    is_paddle_slap = True
        elif not has_win_pw:
            is_generic_liquid_impact = True

    tau_fl_cont = 0.075 / (max(visc_cst, 1.0) ** 0.25)

    # G.2: Solid object dropped into water (`object_drop` — causal sorted bubbles, unified continuous tau!)
    if is_free_fall_drop:
        raw_pw_48k = _causal_hold_to_48k(t_d, pw_d, n_samples)
        pw_48k = _causal_one_pole_lp(raw_pw_48k, tau_fl_cont)
        # A freely dropped body stops supplying work once it seats. Subsequent
        # particle jitter can only modulate the decaying surface-wave energy.
        clock = np.arange(n_samples)/SR
        last = np.searchsorted(t_d[nz_ee], clock, side="right")-1
        if len(nz_ee):
            age = clock-t_d[nz_ee[np.maximum(last, 0)]]
            period = 2*math.pi*math.sqrt(vessel_r_m/(1.841*9.81))
            pw_48k *= np.where(last >= 0, np.exp(-np.maximum(age, 0.)/(period/3)), 0.)
        else:
            pw_48k[:] = 0.
        pw_48k[pw_48k < 1.0e-6] = 0.0
        submerged_mask = pw_48k > 1.0e-5
        flow_mod = np.where(submerged_mask, 0.85, 0.0)
        bub_rate_48k = np.where(submerged_mask, np.clip(30.0 * (pw_48k / 0.08), 0.0, 65.0), 0.0)
        slap_evs = []
        plunge_bubs: list[tuple[float, float, float]] = []
        for idx_e in nz_ee:
            te = float(t_d[idx_e])
            eb = float(ee_d[idx_e])
            slap_evs.append(DiscreteStrikeEvent(time_s=te, energy_j=eb, event_role="water_slap"))
            # Quadratic drag during submerged travel partitions the entry
            # work between the splash and the damped bottom contact.
            diameter = min(spec_d_fl or (.043,))
            basin_dims = bodies.get("support", {}).get("dims_m")
            height = basin_dims[2] if basin_dims else vessel_h_m
            depth = max(diameter/2, (height-diameter)/2)
            speed = math.sqrt(2*eb/max(mass_kg, .001))
            area = math.pi*(diameter/2)**2
            drag = resolve_si_material(fluid_name).density_kg_m3 * .47 * area
            retained = math.exp(-drag*depth/max(mass_kg, .001))
            # Integrating dv/dz = -rho*Cd*A*v/(2*m) along the submerged path.
            exponent = drag*depth/(2*max(mass_kg, .001))
            travel_time = depth/max(speed, .01)*math.expm1(min(exponent, 30.))/max(exponent, 1e-12)
            tap_time = te + travel_time
            slap_evs[-1].energy_j = eb*(1-retained)
            if tap_time < duration_s:
                slap_evs.append(DiscreteStrikeEvent(tap_time, eb*retained, event_role="submerged_floor"))
            for off, rb, ab in ((0.012, 0.0044, 0.085), (0.038, 0.0032, 0.062), (0.085, 0.0022, 0.038)):
                if te + off < duration_s:
                    plunge_bubs.append((te + off, rb, ab))
        plunge_bubs.sort(key=lambda d: d[0])
        return observation(
            mechanism_kind="fluid_basin_stir",
            fluid_submode="object_drop",
            duration_s=duration_s,
            n_samples=n_samples,
            seed=seed,
            primary_material="water_coffee",
            secondary_material="ceramic",
            viscosity_cst=visc_cst,
            power_w_48k=pw_48k,
            flow_mod_48k=flow_mod,
            bubble_rate_48k=bub_rate_48k,
            submerged_mask_48k=submerged_mask,
            events=slap_evs,
            droplet_events=plunge_bubs,
            provenance_note="object_plunge_splash_and_cavity_bubble",
        )

    # G.3: Actuated flat paddle (`surface_slap` from t=0 geometry!) or generic liquid impact (`liquid_impact`)
    if is_paddle_slap or (len(nz_ee) > 0 and is_generic_liquid_impact):
        raw_pw_48k = _causal_hold_to_48k(t_d, pw_d, n_samples)
        pw_48k = _causal_one_pole_lp(raw_pw_48k, tau_fl_cont)
        pw_48k[pw_48k < 1.0e-6] = 0.0
        submerged_mask = pw_48k > 1.0e-5
        flow_mod = np.where(submerged_mask, 0.95, 0.0)
        bub_rate_48k = np.where(submerged_mask, np.clip(22.0 * (pw_48k / 0.075), 0.0, 48.0), 0.0)
        slap_evs = []
        drops: list[tuple[float, float, float]] = []
        for idx_e in nz_ee:
            te = float(t_d[idx_e])
            eb = float(ee_d[idx_e])
            slap_evs.append(DiscreteStrikeEvent(time_s=te, energy_j=eb, event_role="water_slap"))
        if is_paddle_slap:
            # The falling edge of wetted work marks withdrawal. Only a blade
            # that has already crossed the surface can carry a draining film.
            radius = math.sqrt(resolve_si_material(fluid_name).surface_tension_n_m /
                               (resolve_si_material(fluid_name).density_kg_m3 * 9.81))
            fall = math.sqrt(2*max(spec_d_fl or (.04,))/9.81)
            peak_w = trough_w = 0.
            lifting = False
            quiet_since = None
            for i in np.flatnonzero(in_win_d):
                power = pw_d[i]
                if ee_d[i] > 1e-8:
                    peak_w = trough_w = max(power, 1e-5)
                    lifting, quiet_since = False, None
                if peak_w <= 0.:
                    continue
                peak_w = max(peak_w, power)
                trough_w = min(trough_w, power)
                # The first decaying crest belongs to the downward stroke.
                # Renewed work after that crest drives the return stroke.
                if trough_w < .35*peak_w and power > max(2*trough_w, .12*peak_w):
                    lifting = True
                if power > .16*peak_w:
                    quiet_since = None
                elif quiet_since is None:
                    quiet_since = t_d[i]
                if power <= 1e-5 or (lifting and quiet_since is not None and t_d[i]-quiet_since >= fall):
                    for multiple in (1., 2.5):
                        time = float(t_d[i]) + multiple*fall
                        if time < duration_s:
                            drops.append((time, radius/math.sqrt(multiple), .018/multiple))
                    peak_w = 0.
        drops.sort(key=lambda d: d[0])
        return observation(
            mechanism_kind="fluid_basin_stir",
            fluid_submode="surface_slap" if is_paddle_slap else "liquid_impact",
            duration_s=duration_s,
            n_samples=n_samples,
            seed=seed,
            primary_material="water_coffee",
            secondary_material="ceramic",
            viscosity_cst=visc_cst,
            power_w_48k=pw_48k,
            flow_mod_48k=flow_mod,
            bubble_rate_48k=bub_rate_48k,
            submerged_mask_48k=submerged_mask,
            events=slap_evs,
            droplet_events=drops,
            provenance_note="flat_hydrodynamic_water_slap_and_lift_drips" if is_paddle_slap else "generic_liquid_surface_impact",
        )

    # Resolve real physical RECEIVER vessel geometry & initial fill fraction ONCE (never mismatched with rendered dims!).
    # Keep `is_fill` and rod `is_horizontal_stir` invariant to container impact events!
    is_shake_pour = (not (is_fill or is_horizontal_stir or is_wall_stir or immersed_body) and
                     (hints.get("cup_receiver") is True or "container" in ch_mats_flat))
    is_pour_or_fill = is_fill or is_vessel_pour or is_shake_pour
    cup_r = 0.026 if is_fill else (0.036 if is_pour_or_fill else 0.048)
    cup_h = 0.135 if is_fill else (0.108 if is_pour_or_fill else 0.120)
    explicit_vessel_dims = False
    receiver_dims = bodies.get("support", {}).get("dims_m")
    if receiver_dims:
        cup_r, cup_h = min(receiver_dims[:2]) / 2.0, receiver_dims[2]
    explicit_init_fill: float | None = None
    prefill_vol_m3: float = 0.0
    explicit_cap_m3: float | None = None

    bq_meta = rc_fluid_meta.get("basin_quadrature", {}) if isinstance(rc_fluid_meta.get("basin_quadrature"), dict) else {}
    fn_panels = (bq_meta.get("funnel", {}) if isinstance(bq_meta.get("funnel"), dict) else {}).get("solid_panels")
    if is_fill and isinstance(fn_panels, list) and len(fn_panels) >= 8:
        try:
            z_tops = [float(p[0][2]) + float(p[1][2]) for p in fn_panels[-4:] if isinstance(p, list) and len(p) >= 2]
            if z_tops:
                cup_h = float(np.clip(max(z_tops) - 0.044, 0.06, 0.25))
        except Exception:
            pass

    for gen_gs in (
        mj_doc.get("condition_geometry") if isinstance(mj_doc, dict) else None,
        fl_trace if isinstance(fl_trace, dict) else None,
        drv_extra_meta,
        row,
    ):
        if not isinstance(gen_gs, dict):
            continue
        for rk in ("receiver_radius_m", "receiver_radius"):
            rv = _finite_num(gen_gs.get(rk))
            if rv is not None and rv > 0.005:
                cup_r = rv
                explicit_vessel_dims = True
        for hk in ("receiver_height_m", "receiver_height"):
            hv = _finite_num(gen_gs.get(hk))
            if hv is not None and hv > 0.015:
                cup_h = hv
                explicit_vessel_dims = True
        iv = _finite_num(gen_gs.get("receiver_initial_fill_fraction"))
        if iv is not None and 0.0 <= iv <= 1.0:
            explicit_init_fill = iv
        pv = _finite_num(gen_gs.get("receiver_prefill_volume_m3"))
        if pv is not None and pv >= 0.0:
            prefill_vol_m3 = pv
        cv = _finite_num(gen_gs.get("receiver_capacity_m3"))
        if cv is not None and cv > 1.0e-6:
            explicit_cap_m3 = cv

    for rec_gs in (
        mj_doc.get("receiver_geometry") if isinstance(mj_doc, dict) else None,
        fl_trace.get("receiver_geometry") if isinstance(fl_trace, dict) else None,
        drv_extra_meta.get("receiver_geometry"),
        row.get("receiver_geometry"),
    ):
        if not isinstance(rec_gs, dict):
            continue
        for rk in ("receiver_radius_m", "radius_m", "receiver_radius"):
            rv = _finite_num(rec_gs.get(rk))
            if rv is not None and rv > 0.005:
                cup_r = rv
                explicit_vessel_dims = True
        for hk in ("receiver_height_m", "height_m", "receiver_height"):
            hv = _finite_num(rec_gs.get(hk))
            if hv is not None and hv > 0.015:
                cup_h = hv
                explicit_vessel_dims = True
        for ik in ("initial_fill_fraction", "receiver_initial_fill_fraction"):
            iv = _finite_num(rec_gs.get(ik))
            if iv is not None and 0.0 <= iv <= 1.0:
                explicit_init_fill = iv
        for pk in ("prefill_volume_m3", "receiver_prefill_volume_m3"):
            pv = _finite_num(rec_gs.get(pk))
            if pv is not None and pv >= 0.0:
                prefill_vol_m3 = pv
        for ck in ("capacity_m3", "receiver_capacity_m3"):
            cv = _finite_num(rec_gs.get(ck))
            if cv is not None and cv > 1.0e-6:
                explicit_cap_m3 = cv

    v_cup_cap_m3 = max(explicit_cap_m3 if explicit_cap_m3 is not None else (math.pi * (cup_r ** 2) * cup_h), 1.0e-6)
    f_init_fallback = explicit_init_fill if explicit_init_fill is not None else float(np.clip(prefill_vol_m3 / v_cup_cap_m3, 0.0, 0.98))

    def _compute_causal_cup_fill(f_rec_m: np.ndarray) -> np.ndarray:
        if explicit_init_fill is not None:
            return np.clip(explicit_init_fill + (liq_vol_m3 / v_cup_cap_m3) * np.maximum(f_rec_m - f_rec_m[0], 0.0), 0.0, 0.98)
        return np.clip((prefill_vol_m3 + liq_vol_m3 * f_rec_m) / v_cup_cap_m3, 0.0, 0.98)

    def _causal_fallback_fill(pw_series: np.ndarray, scale: float) -> np.ndarray:
        # Integrate PREVIOUS held power over elapsed interval so idle prefixes never credit future onset power!
        dt_fb = np.maximum(np.diff(t_d, prepend=float(t_d[0])), 0.0)
        prev_pw = np.r_[0.0, pw_series[:-1]] if len(pw_series) else np.zeros(0, dtype=np.float64)
        work_j = np.cumsum(prev_pw * dt_fb)
        # Scale by resolved cup capacity relative to nominal 0.25 L cup.
        cap_factor = 2.5e-4 / max(v_cup_cap_m3, 1.0e-6)
        return np.clip(f_init_fallback + (work_j / 0.85) * scale * min(cap_factor, 10.0), 0.0, 0.98)

    def receiver_jet_power():
        flow = liq_vol_m3 * q_in_d
        head = funnel_head(bodies) if is_fill else None
        if head is not None:
            liquid = resolve_si_material(hints.get("liquid") or "water")
            return liquid.density_kg_m3 * 9.81 * head * np.maximum(flow, 0.0)
        return np.where(q_in_d > 0.003, np.clip(0.095 * ((flow / 4.5e-5) ** 0.85), 0.0, 0.38), 0.0)

    def metered_jet_at_audio_rate(open_w, enclosed_w):
        requested = _causal_hold_to_48k(t_d, open_w, n_samples)
        if has_rec_trace and has_pw_meter:
            # Arrival fractions can lead the force meter by a driver frame.
            # Spend earlier mechanical work on delayed impingement, reserving
            # the enclosed-motion share. New deficits cannot borrow future work.
            supply = _causal_hold_to_48k(t_d, np.maximum(pw_d-enclosed_w, 0.), n_samples)
            deficit = np.maximum.accumulate(np.maximum(0., np.cumsum(requested-supply)))
            requested = np.maximum(0., requested-np.diff(deficit, prepend=0.))
        return requested

    def _finalize_vessel_obs(obs: CausalSceneObservation, mix_coef: float) -> CausalSceneObservation:
        # Ensure rendered vessel radius/height and vessel_cup_mix describe the EXACT SAME vessel!
        if explicit_vessel_dims:
            obs.vessel_radius_m = cup_r
            obs.vessel_height_m = cup_h
        eff_r = max(obs.vessel_radius_m, 0.008)
        eff_h = obs.vessel_height_m
        asp = float(np.clip((eff_h / eff_r - 0.35) / 1.35, 0.15, 1.0))
        obs.vessel_cup_mix = round(mix_coef * asp, 4) if mix_coef > 0.0 else 0.0
        return obs

    # G.4: Shake / Swirl -> Open Receiver Impingement -> Empty-Cup Return -> Container Set-Down
    if is_shake_pour:
        if has_rec_trace:
            pw_open_d = receiver_jet_power()
            pw_aux_d = np.where((pw_d > 1.0e-5) & (f_src_d > 0.025) & (q_in_d <= 0.0030), pw_d * f_src_d, 0.0)
            fill_d = _compute_causal_cup_fill(f_rec_mono_d)
        else:
            in_pour = pw_d >= 0.085
            if "receiver" in ch_mats_flat:
                # With only a single work meter, a brief wave hitting the cup
                # wall can exceed the jet threshold. Establish sustained flow
                # only after enough work to raise the inventory by a cup radius.
                step = np.diff(t_d, prepend=t_d[0])
                work = np.cumsum(np.r_[0., (pw_d*in_pour)[:-1]]*step)
                since_open = work-np.maximum.accumulate(np.where(in_pour, 0., work))
                lift_work = resolve_si_material(fluid_name).density_kg_m3*liq_vol_m3*9.81*cup_r
                in_pour &= since_open >= lift_work
            pw_open_d = np.where(in_pour, pw_d, 0.0)
            pw_aux_d = np.where((pw_d > 1.0e-5) & (~in_pour), pw_d, 0.0)
            fill_d = _causal_fallback_fill(pw_open_d, 0.54)

        raw_open_48k = metered_jet_at_audio_rate(pw_open_d, pw_aux_d)
        raw_aux_48k = _causal_hold_to_48k(t_d, pw_aux_d, n_samples)
        pw_48k = _causal_one_pole_lp(raw_open_48k, 0.022)
        aux_48k = _causal_one_pole_lp(raw_aux_48k, 0.030)
        pw_48k[pw_48k < 1.0e-6] = 0.0
        aux_48k[aux_48k < 1.0e-6] = 0.0

        init_f0 = float(fill_d[0]) if len(fill_d) else f_init_fallback
        fill_48k = _causal_lp_from_init(_causal_hold_to_48k(t_d, fill_d, n_samples), 0.040, init_f0)
        br_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_d, br_d, n_samples), 0.028)
        dp_dt = np.abs(np.diff(_causal_one_pole_lp(raw_open_48k, 0.020), prepend=0.0)) * SR
        crest_obs = _causal_one_pole_lp(np.clip(dp_dt / 0.35, 0.0, 1.5), 0.035)
        flow_mod = np.where(pw_48k > 1.0e-6, np.clip(0.48 + 0.85 * br_48k + 0.55 * crest_obs, 0.0, 1.95), 0.0)
        submerged_mask = (pw_48k > 1.0e-5) | (aux_48k > 1.0e-5)
        visc_bub_att = (max(visc_cst, 1.0)) ** (-0.82)
        bub_rate_48k = np.where(
            pw_48k > 1.0e-5,
            np.clip((135.0 * ((pw_48k / 0.11) ** 0.85) + 65.0 * crest_obs * (pw_48k > 0.010)) * visc_bub_att, 0.0, 290.0),
            0.0,
        )
        setdown_evs = [DiscreteStrikeEvent(time_s=float(t_d[i]), energy_j=float(ee_d[i]), event_role="set_down") for i in nz_ee]
        return _finalize_vessel_obs(observation(
            mechanism_kind="fluid_basin_stir",
            fluid_submode="shake_pour",
            duration_s=duration_s,
            n_samples=n_samples,
            seed=seed,
            primary_material="water_coffee",
            secondary_material="glass",
            vessel_radius_m=cup_r,
            vessel_height_m=cup_h,
            viscosity_cst=visc_cst,
            power_w_48k=pw_48k,
            aux_power_w_48k=aux_48k,
            flow_mod_48k=flow_mod,
            bubble_rate_48k=bub_rate_48k,
            fill_fraction_48k=fill_48k,
            submerged_mask_48k=submerged_mask,
            events=setdown_evs,
            provenance_note="enclosed_shake_open_pour_and_setdown",
        ), 0.56)

    # G.5: Gentle open-cup side-to-side sloshing (preserve discrete impact events & causal onset!)
    if is_slosh:
        slosh_visc = visc_cst if has_explicit_visc or hints.get("liquid") else 2.1
        raw_pw_48k = _causal_hold_to_48k(t_d, pw_d * 0.65, n_samples)
        pw_48k = _causal_one_pole_lp(raw_pw_48k, 0.085)
        pw_48k[raw_pw_48k <= 0.0] = 0.0
        br_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_d, br_d, n_samples), 0.040)
        submerged_mask = pw_48k > 1.0e-6
        dp_dt = np.abs(np.diff(pw_48k, prepend=0.0)) * SR
        flow_mod = np.where(submerged_mask, np.clip(0.32 + 0.65 * br_48k + 1.8 * dp_dt, 0.0, 1.4), 0.0)
        bub_rate_48k = np.where(submerged_mask, np.clip(5.5 * (pw_48k / 0.018), 0.0, 10.0), 0.0)
        source_dims = bodies.get("specimen", {}).get("dims_m")
        fill = np.empty(0)
        if source_dims:
            capacity = math.pi * ((min(source_dims[:2]) / 2.0) ** 2) * source_dims[2]
            fill = np.full(n_samples, np.clip(liq_vol_m3 / capacity, 0.0, 1.0))
        slosh_evs = [DiscreteStrikeEvent(time_s=float(t_d[i]), energy_j=float(ee_d[i]), event_role="basin_hit") for i in nz_ee]
        return observation(
            mechanism_kind="fluid_basin_stir",
            fluid_submode="slosh",
            duration_s=duration_s,
            n_samples=n_samples,
            seed=seed,
            primary_material="milk_liquid",
            secondary_material="ceramic",
            viscosity_cst=slosh_visc,
            power_w_48k=pw_48k,
            flow_mod_48k=flow_mod,
            bubble_rate_48k=bub_rate_48k,
            submerged_mask_48k=submerged_mask,
            fill_fraction_48k=fill,
            events=slosh_evs,
            provenance_note="gentle_cup_wall_slosh",
        )

    # G.6: Continuous / Intermittent Pour, Vessel Fill, and Basin / Wall Stir
    pw_aux_d = np.zeros_like(pw_d, dtype=np.float64)
    if is_pour_or_fill:
        if has_rec_trace:
            pw_open_d = receiver_jet_power()
            pw_aux_d = np.where((pw_d > 1.0e-5) & (f_src_d > 0.025) & (q_in_d <= 0.0030), pw_d * f_src_d, 0.0)
            fill_d = _compute_causal_cup_fill(f_rec_mono_d)
        else:
            pw_open_d = pw_d.copy()
            head = funnel_head(bodies) if is_fill else None
            if head:
                density = resolve_si_material(fluid_name).density_kg_m3
                dt = np.diff(t_d, prepend=t_d[0])
                volume = np.cumsum(np.r_[0., pw_open_d[:-1]]*dt)/(density*9.81*head)
                fill_d = np.clip(f_init_fallback + np.minimum(volume, liq_vol_m3)/v_cup_cap_m3, 0., .98)
            else:
                fill_d = _causal_fallback_fill(pw_open_d, 0.72 if is_fill else 0.54)
        tau_settle = 0.022
    else:
        pw_open_d = pw_d.copy()
        fill_d = np.full_like(pw_d, f_init_fallback, dtype=np.float64)
        tau_settle = 0.075 / (max(visc_cst, 1.0) ** 0.25)

    raw_pw_48k = metered_jet_at_audio_rate(pw_open_d, pw_aux_d)
    raw_aux_48k = _causal_hold_to_48k(t_d, pw_aux_d, n_samples)
    br_48k = _causal_one_pole_lp(_causal_hold_to_48k(t_d, br_d, n_samples), 0.028)
    pw_48k = _causal_one_pole_lp(raw_pw_48k, tau_settle)
    aux_48k = _causal_one_pole_lp(raw_aux_48k, 0.030)
    init_f0 = float(fill_d[0]) if len(fill_d) else f_init_fallback
    fill_48k = _causal_lp_from_init(_causal_hold_to_48k(t_d, fill_d, n_samples, pre_val=init_f0), 0.040, init_f0)

    pw_48k[pw_48k < 1.0e-6] = 0.0
    aux_48k[aux_48k < 1.0e-6] = 0.0

    dp_dt = np.abs(np.diff(_causal_one_pole_lp(raw_pw_48k, 0.020), prepend=0.0)) * SR
    crest_obs = _causal_one_pole_lp(np.clip(dp_dt / 0.35, 0.0, 1.5), 0.035)

    if is_fill:
        flow_mod = np.clip(0.48 + 0.88 * fill_48k + 0.45 * crest_obs, 0.0, 2.05)
    else:
        flow_mod = np.clip((0.46 if is_pour_or_fill else 0.34) + 0.82 * br_48k + 0.60 * crest_obs, 0.0, 2.0)
    flow_mod[pw_48k <= 1.0e-6] = 0.0

    submerged_mask = (pw_48k > 1.0e-5) | (aux_48k > 1.0e-5)
    visc_bub_att = (max(visc_cst, 1.0)) ** (-0.82)
    if is_pour_or_fill:
        bub_rate_48k = np.clip((135.0 * ((pw_48k / 0.11) ** 0.90) + 65.0 * crest_obs * (pw_48k > 0.010)) * visc_bub_att, 0.0, 290.0)
    else:
        bub_rate_48k = np.clip((18.0 * ((pw_48k / 0.065) ** 0.82) + 16.0 * crest_obs * (pw_48k > 0.010)) * visc_bub_att, 0.0, 68.0)
    bub_rate_48k[pw_48k <= 1.0e-5] = 0.0

    # Strictly causal pinch-off meniscus drips ONLY on interrupted free jets (`is_pour_or_fill`), never plain stir shutdown!
    droplets = []
    if is_pour_or_fill:
        active_run = 0
        last_drip_t = -10.0
        for k in range(len(t_d)):
            tk = float(t_d[k])
            if tk < 0.0 or tk >= duration_s:
                continue
            if pw_open_d[k] > 0.012:
                active_run += 1
            elif pw_open_d[k] <= 1.0e-5:
                if active_run >= 4 and (tk - last_drip_t) > 0.40:
                    for off, r_d, a_d in ((0.035, 0.0020, 0.018), (0.115, 0.0016, 0.011)):
                        if tk + off < duration_s:
                            droplets.append((tk + off, r_d, a_d))
                    last_drip_t = tk
                active_run = 0
        droplets.sort(key=lambda d: d[0])

    wall_events: list[DiscreteStrikeEvent] = []
    if is_wall_stir:
        measured_ws = [
            DiscreteStrikeEvent(time_s=float(t_d[i]), energy_j=float(ee_d[i]), event_role="wall_graze")
            for i in nz_ee
        ]
        wall_events.extend(measured_ws)
    if not wall_events and len(nz_ee):
        role = "set_down" if is_fill else ("basin_hit" if "object" in ch_mats_flat else "water_slap")
        wall_events = [DiscreteStrikeEvent(float(t_d[i]), float(ee_d[i]), event_role=role) for i in nz_ee]
    f_sub = "fill" if is_fill else ("pour" if is_pour_or_fill else ("wall_stir" if is_wall_stir else "stir"))
    if f_sub == "stir" and immersed_body == "spoon":
        # A hemispherical cap displaces liquid on first immersion. Use one
        # elapsed driver interval of work when the entry has no impact packet.
        driven = np.flatnonzero(in_win_d & (pw_d > 1e-6))
        if len(driven):
            i = int(driven[0])
            if ee_d[i] <= 0 and i+1 < len(t_d) and t_d[i+1] < duration_s:
                radius = min(spec_d_fl or (.018,))/2
                energy = min(pw_d[i]*(t_d[i+1]-t_d[i]), 2*math.pi*radius**2*resolve_si_material(fluid_name).surface_tension_n_m)
                wall_events.append(DiscreteStrikeEvent(float(t_d[i+1]), energy, event_role="water_slap"))
            # A short wetted stroke after sustained circulation carries a
            # capillary drop out on the spoon. Detect cessation causally.
            liquid = resolve_si_material(fluid_name)
            capillary = math.sqrt(liquid.surface_tension_n_m/(9.81*liquid.density_kg_m3))
            fall = math.sqrt(2*min(spec_d_fl or (.018,))/9.81)
            wave_period = 2*math.pi*math.sqrt(cup_r/(1.841*9.81))
            circulating, start = False, None
            for j in np.flatnonzero(in_win_d):
                if pw_d[j] > 1.e-5:
                    if start is None:
                        start = t_d[j]
                elif start is not None:
                    elapsed = t_d[j]-start
                    if circulating and fall < elapsed < 2*wave_period and t_d[j]+fall < duration_s:
                        droplets.append((t_d[j]+fall, .85*capillary, .018))
                    circulating |= elapsed >= 2*wave_period
                    start = None
    mix_coef = (0.68 if is_fill else 0.56) if is_pour_or_fill else 0.0
    return _finalize_vessel_obs(observation(
        mechanism_kind="fluid_basin_stir",
        fluid_submode=f_sub,
        duration_s=duration_s,
        n_samples=n_samples,
        seed=seed,
        verified_non_contact=False,
        primary_material=fluid_name,
        secondary_material="ceramic",
        vessel_radius_m=cup_r,
        vessel_height_m=cup_h,
        viscosity_cst=visc_cst,
        power_w_48k=pw_48k,
        aux_power_w_48k=aux_48k,
        flow_mod_48k=flow_mod,
        bubble_rate_48k=bub_rate_48k,
        fill_fraction_48k=fill_48k,
        submerged_mask_48k=submerged_mask,
        events=wall_events,
        droplet_events=droplets,
        provenance_note=f"causal_observed_{f_sub}_nu_{visc_cst:.1f}cSt",
    ), mix_coef)
