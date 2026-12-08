"""Telemetry extraction: causality, variant matching and contracts."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.dsp import (
    _causal_hold_to_48k,
)
from sensetwin.sensors.audio.pbr_engine.extraction.contact_meter import (
    _compress_heavy_load,
    _deterministic_physical_seed,
)
from sensetwin.sensors.audio.pbr_engine.extraction.materials import (
    _deep_merge_contact_materials,
)
from sensetwin.sensors.audio.pbr_engine.extraction.evidence_paths import (
    _find_evidence_files,
    _resolve_verified_driver_path,
)
from sensetwin.sensors.audio.pbr_engine.extraction.debounce import (
    causal_debounce_sliding_load,
)
from sensetwin.sensors.audio.pbr_engine.extraction.channels import (
    compile_generic_channels,
)
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.physics.strike import (
    resolve_strike_kinematics,
)


def _write_npz(path: Path, **arrays) -> str:
    np.savez(path, **arrays)
    return str(path)


def _roots(tmp_path: Path) -> dict[str, Path]:
    return {"canonical": tmp_path, "contacts": tmp_path}


def _write_source_json(tmp_path: Path, name: str, doc: dict) -> str:
    p = tmp_path / name
    raw = json.dumps(doc).encode("utf-8")
    p.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_m2_seed_invariance_and_input_validation():
    s1 = _deterministic_physical_seed(("rigid_impact", "hardwood", "steel"))
    s2 = _deterministic_physical_seed(("rigid_impact", "hardwood", "steel"))
    s3 = _deterministic_physical_seed(("rigid_impact", "aluminum", "steel"))
    assert s1 == s2 and s1 != s3
    # Legacy positional signature ignores duration/telemetry args
    assert _deterministic_physical_seed(1.0, 48000, 0.5) == _deterministic_physical_seed(9.0, 432000, 99.0)

    # Input validation: reject NaN, non-monotonic time, mismatched lengths, non-positive knee
    with pytest.raises(ValueError):
        _causal_hold_to_48k(np.array([0.0, np.nan]), np.array([1.0, 1.0]), 480)
    with pytest.raises(ValueError):
        _causal_hold_to_48k(np.array([0.1, 0.05]), np.array([1.0, 1.0]), 480)
    with pytest.raises(ValueError):
        _causal_hold_to_48k(np.array([0.0, 0.1]), np.array([1.0]), 480)
    with pytest.raises(ValueError):
        _compress_heavy_load(np.array([10.0]), knee_n=0.0)
    # compile_generic_channels must not iterate a bare string "steel" into single chars
    out = compile_generic_channels({"scene_channels": [("slide", "steel")]}, {})
    assert out == [("slide", ("steel",))]


def test_m2_exact_variant_matching_and_sha_verification(tmp_path):
    (tmp_path / "AA_states.npz").write_bytes(b"wrong")
    (tmp_path / "A_states.npz").write_bytes(b"right")
    ev = _find_evidence_files(tmp_path, {"evidence_dir": tmp_path, "variant": "A"})
    assert Path(ev["states_npz"]).name == "A_states.npz"

    drv = tmp_path / "drv.npz"
    drv.write_bytes(b"payload")
    good_sha = hashlib.sha256(b"payload").hexdigest()
    assert _resolve_verified_driver_path(tmp_path, {"driver": str(drv), "driver_sha256": good_sha}) == drv
    with pytest.raises(ValueError):
        _resolve_verified_driver_path(tmp_path, {"driver": str(drv), "driver_sha256": "0" * 64})


def test_m2_deep_merge_contact_materials_and_resolve_strike_kinematics():
    base = {"*/Rail/*": {"mu_sliding": 0.4, "kd": 120.0, "ke": 1e5}}
    over = {"*/Rail/*": {"mu_sliding": 0.15}}
    merged = _deep_merge_contact_materials(base, over)
    assert merged["*/Rail/*"]["mu_sliding"] == 0.15
    assert merged["*/Rail/*"]["kd"] == 120.0
    assert merged["*/Rail/*"]["ke"] == 1e5

    # Static receiver excluded from reduced mass; zero-speed work recovery; out-of-range dropped
    obs = CausalSceneObservation(
        mechanism_kind="rigid_impact",
        duration_s=0.2,
        n_samples=9600,
        seed=2026,
        primary_material="steel",
        secondary_material="hardwood",
        mass_kg=0.2,
        target_mass_kg=10.0,
        primary_is_static=False,
        secondary_is_static=True,
        events=[
            DiscreteStrikeEvent(time_s=0.05, energy_j=0.01, v_impact_m_s=0.0),
            DiscreteStrikeEvent(time_s=0.25, energy_j=0.01, v_impact_m_s=0.5),
            DiscreteStrikeEvent(time_s=-0.01, energy_j=0.01, v_impact_m_s=0.5),
        ],
    )
    resolve_strike_kinematics(obs)
    assert len(obs.events) == 1
    assert obs.events[0].energy_j == pytest.approx(0.01)
    assert obs.events[0].v_impact_m_s == pytest.approx(math.sqrt(2.0 * 0.01 / 0.2))
    assert obs.events[0].tau_c_s is not None and obs.events[0].tau_c_s > 0.0


def test_m2_debounce_liftoff_reset():
    # Two bursts separated by a 20 mm liftoff gap must reset cleanly without bleeding across the gap
    t = np.linspace(0.0, 0.2, 41)
    load = np.zeros_like(t)
    load[4:14] = 5.0
    load[26:36] = 5.0
    slip = np.full_like(t, 0.2)
    gap = np.zeros_like(t)
    gap[14:26] = 0.02
    debounced, active = causal_debounce_sliding_load(t, load, slip, gap)
    assert float(np.max(debounced[14:26])) == 0.0
    assert not np.any(active[14:26])
    assert float(np.max(debounced[28:35])) > 0.0


def test_m2_p2_inplace_wood_spin_not_silenced_and_causal_seam(tmp_path):
    t = np.linspace(0.0, 0.2, 41)
    drv = _write_npz(tmp_path / "spin_drv.npz", times=t, power_w=np.full_like(t, 0.05))
    contact = _write_npz(
        tmp_path / "spin_contact.npz",
        times=t,
        support_load_n=np.full_like(t, 4.0),
        slip_speed_m_s=np.zeros_like(t),
        traversal_speed_m_s=np.zeros_like(t),
        angular_speed_rad_s=np.full_like(t, 35.0),
    )
    row = {
        "driver": drv,
        "contact_npz_path": contact,
        "variant": "A",
        "scene_channels": [("slide", ("hardwood", "hardwood"))],
    }
    obs = extract_scene_observation(row, _roots(tmp_path), 0.2)
    assert not obs.verified_non_contact
    assert obs.slide_submode == "wood_spin"
    assert float(np.max(obs.angular_speed_48k)) > 30.0
    assert float(np.max(obs.travel_speed_48k)) == 0.0

    # Seam crossing: store panel state in seam_state_48k, NOT aux_power_w_48k, and stay strictly causal
    def _seam_obs(cross_late: bool):
        t_s = np.linspace(0.0, 0.3, 61)
        pos_x = np.linspace(-0.08, -0.02, len(t_s))
        if cross_late:
            pos_x[40:] = np.linspace(0.01, 0.06, len(t_s) - 40)
        b_state = np.zeros((len(t_s), 13))
        b_state[:, 0] = pos_x
        b_state[:, 7] = 0.4
        if cross_late:
            b_state[40, 9] = 0.08  # vertical perturbation when crossing seam at t=0.20 s
        d = _write_npz(tmp_path / f"seam_drv_{cross_late}.npz", times=t_s, power_w=np.zeros_like(t_s))
        c = _write_npz(
            tmp_path / f"seam_c_{cross_late}.npz",
            times=t_s,
            support_load_n=np.full_like(t_s, 6.0),
            slip_speed_m_s=np.full_like(t_s, 0.4),
            traversal_speed_m_s=np.full_like(t_s, 0.4),
            body_state=b_state,
        )
        return extract_scene_observation(
            {
                "driver": d,
                "contact_npz_path": c,
                "variant": "A",
                "scene_channels": [("slide", ("hardwood", "wood")), ("slide", ("hardwood", "metal"))],
            },
            _roots(tmp_path),
            0.3,
        )

    o_no = _seam_obs(False)
    o_yes = _seam_obs(True)
    assert o_no.slide_submode == "seam_cross" and o_yes.slide_submode == "seam_cross"
    assert int(o_yes.seam_state_48k[-1]) == 1 and int(o_no.seam_state_48k[-1]) == 0
    # Prefix before t=0.20 s (sample 9600) must be identical regardless of late seam crossing
    np.testing.assert_array_equal(o_no.seam_state_48k[:9000], o_yes.seam_state_48k[:9000])
    # aux_power_w_48k must NOT get fabricated 1.0 W when power_w == 0
    if len(o_yes.aux_power_w_48k):
        assert float(np.max(o_yes.aux_power_w_48k)) < 0.5


def test_m2_p1_events_empty_no_joint_hijack_and_relative_slip_and_causal_pose(tmp_path):
    t = np.linspace(0.0, 0.2, 41)
    # Mechanical joint driver with empty events_json="{}" must NOT be hijacked into P1 rigid impact
    drv_j = _write_npz(tmp_path / "joint_drv.npz", times=t, events_json=np.array("{}"), power_w=np.full_like(t, 0.1))
    joint_sidecar = _write_npz(
        tmp_path / "joint_side.npz",
        times=t,
        signed_velocity=np.concatenate([np.full(20, 0.3), np.full(21, -0.3)]),
        recorded_load_n=np.full_like(t, 8.0),
    )
    obs_j = extract_scene_observation(
        {
            "driver": drv_j,
            "joint_npz_path": joint_sidecar,
            "variant": "A",
            "scene_channels": [("joint", ("wood drawer", "steel runner"))],
        },
        _roots(tmp_path),
        0.2,
    )
    assert obs_j.mechanism_kind == "joint_lugre_and_seal"
    assert obs_j.joint_submode == "wood_drawer"
    # Signed velocity preserved for LuGre (both + and - survive!)
    assert float(np.max(obs_j.slip_speed_48k)) > 0.2
    assert float(np.min(obs_j.slip_speed_48k)) < -0.2

    # Bare impact driver without events_json routes to rigid impact (not fluid_basin_stir)
    drv_bare = _write_npz(
        tmp_path / "bare.npz",
        times=np.array([0.0, 0.05, 0.1]),
        event_energy_j=np.array([0.0, 0.004, 0.0]),
    )
    obs_bare = extract_scene_observation(
        {"driver": drv_bare, "variant": "A", "scene_channels": [("impact", ("steel", "hardwood"))]},
        _roots(tmp_path),
        0.1,
    )
    assert obs_bare.mechanism_kind == "solid_block_slide_impact"
    assert len(obs_bare.events) == 1

    # Two co-translating bodies -> zero relative slip + causal pose lookup
    def _pose_obs(late_shift: float):
        tp = np.array([0.0, 0.04, 0.08, 0.12])
        poses = np.zeros((4, 2, 7))
        for k, tk in enumerate(tp):
            poses[k, 0, :3] = [tk, 0.0, 0.0]
            poses[k, 1, :3] = [tk, 0.0, 0.05]
            poses[k, 0, 6] = 1.0
            poses[k, 1, 6] = 1.0
        # Late pose jump after the event at t=0.05 s
        poses[2:, 1, 0] += late_shift
        st = _write_npz(tmp_path / f"st_{late_shift}.npz", times=tp, poses_xyzw=poses)
        dr = _write_npz(
            tmp_path / f"dr_{late_shift}.npz",
            times=tp,
            events_json=json.dumps({"events": [{"time_s": 0.05, "energy_j": 0.002, "v_impact_m_s": 0.3}]}),
        )
        return extract_scene_observation(
            {
                "driver": dr,
                "variant": "A",
                "evidence_files": {"states_npz": st},
                "scene_channels": [("impact", ("steel", "hardwood"))],
            },
            _roots(tmp_path),
            0.12,
        )

    o1 = _pose_obs(0.0)
    o2 = _pose_obs(5.0)
    assert (o1.events[0].rel_dx_m, o1.events[0].rel_dy_m, o1.events[0].rel_dz_m) == (
        o2.events[0].rel_dx_m, o2.events[0].rel_dy_m, o2.events[0].rel_dz_m
    )
    if len(o1.slip_speed_48k):
        assert float(np.max(np.abs(o1.slip_speed_48k[:2400]))) < 1e-6


def test_m2_p3_causal_drawer_stops_and_wood_spin_power_only(tmp_path):
    # Causal drawer stop: adding a late second stop must NOT backdate or alter the first stop
    def _drawer_obs(second_stop: bool):
        t = np.linspace(0.0, 0.4, 81)
        sv = np.zeros_like(t)
        sv[5:20] = 0.25  # first stroke ends at idx 20 (t=0.10 s)
        if second_stop:
            sv[45:65] = -0.35  # second stroke ends at idx 65 (t=0.325 s)
        d = _write_npz(tmp_path / f"dr_d_{second_stop}.npz", times=t, power_w=np.abs(sv) * 2.0)
        j = _write_npz(tmp_path / f"dr_j_{second_stop}.npz", times=t, signed_velocity=sv, recorded_load_n=np.full_like(t, 6.0))
        return extract_scene_observation(
            {"driver": d, "joint_npz_path": j, "variant": "A", "scene_channels": [("joint", ("wood drawer", "steel runner"))]},
            _roots(tmp_path),
            0.4,
        )

    d1 = _drawer_obs(False)
    d2 = _drawer_obs(True)
    assert len(d1.events) >= 1 and len(d2.events) > len(d1.events)
    assert d1.events[0].time_s == pytest.approx(d2.events[0].time_s)
    assert d1.events[0].energy_j == pytest.approx(d2.events[0].energy_j)

    # Branch D: Power-only wood_spin at 1e-7 W must not raise IndexError and must keep mu*N*v == pw
    drv_ws = _write_npz(
        tmp_path / "ws_low.npz",
        times=np.linspace(0.0, 0.1, 21),
        power_w=np.full(21, 1e-7),
    )
    obs_ws = extract_scene_observation(
        {"driver": drv_ws, "variant": "A", "scene_channels": [("slide", ("hardwood", "hardwood"))]},
        _roots(tmp_path),
        0.1,
    )
    assert obs_ws.slide_submode == "wood_spin"
    assert obs_ws.n_samples == 4800
    assert len(obs_ws.load_n_48k) == 4800
    mask = obs_ws.power_w_48k > 1e-8
    assert int(np.sum(mask)) > 4000
    lhs = obs_ws.contact_mu * obs_ws.load_n_48k[mask] * np.abs(obs_ws.slip_speed_48k[mask])
    np.testing.assert_allclose(lhs, obs_ws.power_w_48k[mask], rtol=1e-3, atol=1e-10)


def test_m2_p4_p5_soft_and_fracture_fixes(tmp_path):
    t = np.linspace(0.0, 0.2, 21)

    # Stationary cloth with nonzero constant rel_pos -> zero frame-0 rub
    sha_cloth = _write_source_json(
        tmp_path,
        "cloth_src.json",
        {"samples": [{"time_s": float(ti), "state": {"rel": 0.25, "contact_area": 0.02}} for ti in t]},
    )
    drv_cloth = _write_npz(
        tmp_path / "cloth.npz",
        times=t,
        power_w=np.full_like(t, 0.01),
        physical_source_sha256=np.array(sha_cloth),
    )
    obs_cloth = extract_scene_observation(
        {"driver": drv_cloth, "variant": "A", "scene_channels": [("deform", ("cotton fabric", "cotton fabric"))]},
        _roots(tmp_path),
        0.2,
    )
    if len(obs_cloth.slip_speed_48k):
        assert float(np.max(np.abs(obs_cloth.slip_speed_48k[:100]))) < 1e-6

    # no_contact=True masks open-cell foam
    sha_foam = _write_source_json(
        tmp_path,
        "foam_src.json",
        {"samples": [{"time_s": float(ti), "state": {"compression": float(i) * 0.02, "no_contact": True}} for i, ti in enumerate(t)]},
    )
    drv_foam = _write_npz(
        tmp_path / "foam.npz",
        times=t,
        power_w=np.zeros_like(t),
        physical_source_sha256=np.array(sha_foam),
    )
    obs_foam = extract_scene_observation(
        {"driver": drv_foam, "variant": "A", "scene_channels": [("deform", ("open cell foam", "hardwood"))]},
        _roots(tmp_path),
        0.2,
    )
    assert obs_foam.verified_non_contact

    # Cloth strap snap is reachable (not shadowed by wood_fan_snap) and rope 'broken' crossing emits event
    sha_rope = _write_source_json(
        tmp_path,
        "rope_src.json",
        {"samples": [{"time_s": float(ti), "state": {"tension": 30.0 if ti < 0.1 else 0.0, "broken": bool(ti >= 0.1)}} for ti in t]},
    )
    drv_rope = _write_npz(
        tmp_path / "rope.npz",
        times=t,
        power_w=np.where(t < 0.1, 0.05, 0.0),
        physical_source_sha256=np.array(sha_rope),
    )
    obs_rope = extract_scene_observation(
        {"driver": drv_rope, "variant": "A", "scene_channels": [("deform", ("cotton rope", "steel"))]},
        _roots(tmp_path),
        0.2,
    )
    assert obs_rope.soft_submode != "wood_fan_snap"
    assert len(obs_rope.events) >= 1

    # Last paper frame fold/tear event is processed (not skipped by range(len-1))
    t_p = np.array([0.0, 0.05, 0.10, 0.15])
    sha_paper = _write_source_json(
        tmp_path,
        "paper_src.json",
        {
            "samples": [
                {"time_s": 0.00, "state": {"opening": 0.0}},
                {"time_s": 0.05, "state": {"opening": 0.0}},
                {"time_s": 0.10, "state": {"opening": 0.0}},
                {"time_s": 0.15, "state": {"opening": 0.08}},
            ]
        },
    )
    drv_paper = _write_npz(
        tmp_path / "paper.npz",
        times=t_p,
        power_w=np.array([0.0, 0.0, 0.0, 0.08]),
        physical_source_sha256=np.array(sha_paper),
    )
    obs_paper = extract_scene_observation(
        {"driver": drv_paper, "variant": "A", "scene_channels": [("deform", ("paper sheet",))]},
        _roots(tmp_path),
        0.2,
    )
    assert not obs_paper.verified_non_contact
    assert float(np.max(obs_paper.power_w_48k)) > 0.0 or len(obs_paper.events) > 0


def test_m2_p6_fluid_causal_droplets_and_stir_no_fake_pinch_off(tmp_path):
    t = np.linspace(0.0, 0.3, 61)
    # object_drop droplets must be sorted chronologically and NEVER earlier than impact time
    ee = np.zeros_like(t)
    ee[50] = 0.02  # impact at t = 0.25 s (close to duration 0.30 s)
    drv_drop = _write_npz(tmp_path / "drop.npz", times=t, event_energy_j=ee, power_w=np.zeros_like(t))
    obs_drop = extract_scene_observation(
        {"driver": drv_drop, "variant": "A", "scene_channels": [("fluid", ("steel sphere", "water"))]},
        _roots(tmp_path),
        0.3,
    )
    if obs_drop.droplet_events:
        dts = [d[0] for d in obs_drop.droplet_events]
        assert dts == sorted(dts)
        assert all(0.25 - 1e-6 <= d < 0.3 for d in dts)

    # Plain stir shutdown must NOT emit fake withdrawal pinch-off drips
    drv_stir = _write_npz(
        tmp_path / "stir.npz",
        times=t,
        power_w=np.where(t < 0.15, 0.03, 0.0),
    )
    obs_stir = extract_scene_observation(
        {"driver": drv_stir, "variant": "A", "scene_channels": [("fluid", ("steel spoon", "water basin"))]},
        _roots(tmp_path),
        0.3,
    )
    assert obs_stir.fluid_submode in {"stir", "wall_stir"}
    late_drips = [d for d in obs_stir.droplet_events if d[0] > 0.16]
    assert len(late_drips) == 0


def test_m2_p7_granular_water_coupling_and_duration_invariance(tmp_path):
    t = np.linspace(0.0, 0.2, 41)
    drv_dry = _write_npz(
        tmp_path / "gran_dry.npz",
        times=t,
        power_w=np.full_like(t, 0.02),
        extra_meta_json=np.array(json.dumps({"water_coupling": False})),
    )
    obs_dry = extract_scene_observation(
        {"driver": drv_dry, "variant": "A", "scene_channels": [("granular", ("sand", "glass"))]},
        _roots(tmp_path),
        0.2,
    )
    assert len(obs_dry.droplet_events) == 0

    # Scoop identity and metered power must be invariant to clip duration
    def _scoop(dur: float):
        ts = np.linspace(0.0, dur, int(round(dur * 200)) + 1)
        pw = np.where(ts < 0.15, 0.04, 0.0)
        d = _write_npz(tmp_path / f"scoop_{dur}.npz", times=ts, power_w=pw)
        return extract_scene_observation(
            {"driver": d, "variant": "A", "scene_channels": [("granular", ("steel scoop", "sand"))]},
            _roots(tmp_path),
            dur,
        )

    s_short = _scoop(0.25)
    s_long = _scoop(1.0)
    assert s_short.granular_submode == s_long.granular_submode
    n_cmp = min(len(s_short.power_w_48k), len(s_long.power_w_48k), 9600)
    assert n_cmp == 9600
    np.testing.assert_allclose(s_short.power_w_48k[:n_cmp], s_long.power_w_48k[:n_cmp], rtol=1e-5, atol=1e-9)
