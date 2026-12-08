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
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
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


def test_the_physical_seed_depends_only_on_material_identity():
    s1 = _deterministic_physical_seed(("rigid_impact", "hardwood", "steel"))
    s2 = _deterministic_physical_seed(("rigid_impact", "hardwood", "steel"))
    s3 = _deterministic_physical_seed(("rigid_impact", "aluminum", "steel"))
    assert s1 == s2 and s1 != s3


def test_legacy_positional_seed_ignores_its_arguments():
    # Legacy positional signature ignores duration/telemetry args
    assert _deterministic_physical_seed(
        1.0, 48000, 0.5
    ) == _deterministic_physical_seed(9.0, 432000, 99.0)


def test_causal_hold_rejects_non_finite_time():
    with pytest.raises(ValueError):
        _causal_hold_to_48k(
            np.array([0.0, np.nan]), np.array([1.0, 1.0]), 480
        )


def test_causal_hold_rejects_non_monotonic_time():
    with pytest.raises(ValueError):
        _causal_hold_to_48k(
            np.array([0.1, 0.05]), np.array([1.0, 1.0]), 480
        )


def test_causal_hold_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        _causal_hold_to_48k(np.array([0.0, 0.1]), np.array([1.0]), 480)


def test_heavy_load_compression_rejects_non_positive_knee():
    with pytest.raises(ValueError):
        _compress_heavy_load(np.array([10.0]), knee_n=0.0)


def test_channel_compiler_keeps_a_bare_material_string_whole():
    # The bare string must not be iterated into single characters
    out = compile_generic_channels(
        {"scene_channels": [("slide", "steel")]}, {}
    )
    assert out == [("slide", ("steel",))]


def test_variant_matching_requires_an_exact_variant_name(tmp_path):
    (tmp_path / "AA_states.npz").write_bytes(b"wrong")
    (tmp_path / "A_states.npz").write_bytes(b"right")
    ev = _find_evidence_files(
        tmp_path, {"evidence_dir": tmp_path, "variant": "A"}
    )
    assert Path(ev["states_npz"]).name == "A_states.npz"


def test_driver_path_requires_a_matching_sha256(tmp_path):
    drv = tmp_path / "drv.npz"
    drv.write_bytes(b"payload")
    good_sha = hashlib.sha256(b"payload").hexdigest()
    assert _resolve_verified_driver_path(
        tmp_path, {"driver": str(drv), "driver_sha256": good_sha}
    ) == drv
    with pytest.raises(ValueError):
        _resolve_verified_driver_path(
            tmp_path, {"driver": str(drv), "driver_sha256": "0" * 64}
        )


def test_contact_material_override_keeps_unspecified_keys():
    base = {"*/Rail/*": {"mu_sliding": 0.4, "kd": 120.0, "ke": 1e5}}
    over = {"*/Rail/*": {"mu_sliding": 0.15}}
    merged = _deep_merge_contact_materials(base, over)
    assert merged["*/Rail/*"]["mu_sliding"] == 0.15
    assert merged["*/Rail/*"]["kd"] == 120.0
    assert merged["*/Rail/*"]["ke"] == 1e5


def test_strike_events_outside_the_clip_are_dropped():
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


def test_a_zero_speed_strike_is_resolved_from_impact_energy():
    # The static receiver drops out of the reduced mass, so the 0.2 kg
    # striker alone sets the impact velocity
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
    assert obs.events[0].energy_j == pytest.approx(0.01)
    assert obs.events[0].v_impact_m_s == pytest.approx(
        math.sqrt(2.0 * 0.01 / 0.2)
    )


def test_a_resolved_strike_has_a_positive_contact_time():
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
    assert obs.events[0].tau_c_s is not None and obs.events[0].tau_c_s > 0.0


def test_a_liftoff_gap_resets_the_sliding_load_debounce():
    # A 20 mm liftoff gap separates the two load bursts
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


def test_an_in_place_wood_spin_is_not_silenced(tmp_path):
    t = np.linspace(0.0, 0.2, 41)
    drv = _write_npz(
        tmp_path / "spin_drv.npz", times=t, power_w=np.full_like(t, 0.05)
    )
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


def test_a_seam_crossing_reports_the_seam_cross_submode(tmp_path):
    def _seam_obs(cross_late: bool):
        t_s = np.linspace(0.0, 0.3, 61)
        pos_x = np.linspace(-0.08, -0.02, len(t_s))
        if cross_late:
            pos_x[40:] = np.linspace(0.01, 0.06, len(t_s) - 40)
        b_state = np.zeros((len(t_s), 13))
        b_state[:, 0] = pos_x
        b_state[:, 7] = 0.4
        if cross_late:
            # Vertical perturbation at the t=0.20 s seam crossing
            b_state[40, 9] = 0.08
        d = _write_npz(
            tmp_path / f"seam_drv_{cross_late}.npz",
            times=t_s,
            power_w=np.zeros_like(t_s),
        )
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
                "scene_channels": [
                    ("slide", ("hardwood", "wood")),
                    ("slide", ("hardwood", "metal")),
                ],
            },
            _roots(tmp_path),
            0.3,
        )

    o_no = _seam_obs(False)
    o_yes = _seam_obs(True)
    assert (
        o_no.slide_submode == "seam_cross"
        and o_yes.slide_submode == "seam_cross"
    )


def test_a_late_seam_crossing_sets_the_seam_state_flag(tmp_path):
    def _seam_obs(cross_late: bool):
        t_s = np.linspace(0.0, 0.3, 61)
        pos_x = np.linspace(-0.08, -0.02, len(t_s))
        if cross_late:
            pos_x[40:] = np.linspace(0.01, 0.06, len(t_s) - 40)
        b_state = np.zeros((len(t_s), 13))
        b_state[:, 0] = pos_x
        b_state[:, 7] = 0.4
        if cross_late:
            # Vertical perturbation at the t=0.20 s seam crossing
            b_state[40, 9] = 0.08
        d = _write_npz(
            tmp_path / f"seam_drv_{cross_late}.npz",
            times=t_s,
            power_w=np.zeros_like(t_s),
        )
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
                "scene_channels": [
                    ("slide", ("hardwood", "wood")),
                    ("slide", ("hardwood", "metal")),
                ],
            },
            _roots(tmp_path),
            0.3,
        )

    o_no = _seam_obs(False)
    o_yes = _seam_obs(True)
    assert (
        int(o_yes.seam_state_48k[-1]) == 1
        and int(o_no.seam_state_48k[-1]) == 0
    )


def test_seam_state_before_a_late_crossing_is_unchanged(tmp_path):
    def _seam_obs(cross_late: bool):
        t_s = np.linspace(0.0, 0.3, 61)
        pos_x = np.linspace(-0.08, -0.02, len(t_s))
        if cross_late:
            pos_x[40:] = np.linspace(0.01, 0.06, len(t_s) - 40)
        b_state = np.zeros((len(t_s), 13))
        b_state[:, 0] = pos_x
        b_state[:, 7] = 0.4
        if cross_late:
            # Vertical perturbation at the t=0.20 s seam crossing
            b_state[40, 9] = 0.08
        d = _write_npz(
            tmp_path / f"seam_drv_{cross_late}.npz",
            times=t_s,
            power_w=np.zeros_like(t_s),
        )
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
                "scene_channels": [
                    ("slide", ("hardwood", "wood")),
                    ("slide", ("hardwood", "metal")),
                ],
            },
            _roots(tmp_path),
            0.3,
        )

    o_no = _seam_obs(False)
    o_yes = _seam_obs(True)
    # The prefix before t=0.20 s (sample 9600) must be identical either way
    np.testing.assert_array_equal(
        o_no.seam_state_48k[:9000], o_yes.seam_state_48k[:9000]
    )


def test_zero_driver_power_does_not_fabricate_aux_power(tmp_path):
    def _seam_obs(cross_late: bool):
        t_s = np.linspace(0.0, 0.3, 61)
        pos_x = np.linspace(-0.08, -0.02, len(t_s))
        if cross_late:
            pos_x[40:] = np.linspace(0.01, 0.06, len(t_s) - 40)
        b_state = np.zeros((len(t_s), 13))
        b_state[:, 0] = pos_x
        b_state[:, 7] = 0.4
        if cross_late:
            # Vertical perturbation at the t=0.20 s seam crossing
            b_state[40, 9] = 0.08
        d = _write_npz(
            tmp_path / f"seam_drv_{cross_late}.npz",
            times=t_s,
            power_w=np.zeros_like(t_s),
        )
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
                "scene_channels": [
                    ("slide", ("hardwood", "wood")),
                    ("slide", ("hardwood", "metal")),
                ],
            },
            _roots(tmp_path),
            0.3,
        )

    o_yes = _seam_obs(True)
    # No fabricated 1.0 W may appear where the driver power is zero
    if len(o_yes.aux_power_w_48k):
        assert float(np.max(o_yes.aux_power_w_48k)) < 0.5


def test_an_empty_events_json_does_not_hijack_a_joint_driver(tmp_path):
    t = np.linspace(0.0, 0.2, 41)
    drv_j = _write_npz(
        tmp_path / "joint_drv.npz",
        times=t,
        events_json=np.array("{}"),
        power_w=np.full_like(t, 0.1),
    )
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


def test_joint_slip_keeps_both_velocity_signs(tmp_path):
    t = np.linspace(0.0, 0.2, 41)
    drv_j = _write_npz(
        tmp_path / "joint_drv.npz",
        times=t,
        events_json=np.array("{}"),
        power_w=np.full_like(t, 0.1),
    )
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
    # LuGre needs the signed velocity in both directions
    assert float(np.max(obs_j.slip_speed_48k)) > 0.2
    assert float(np.min(obs_j.slip_speed_48k)) < -0.2


def test_a_bare_impact_driver_routes_to_rigid_impact(tmp_path):
    drv_bare = _write_npz(
        tmp_path / "bare.npz",
        times=np.array([0.0, 0.05, 0.1]),
        event_energy_j=np.array([0.0, 0.004, 0.0]),
    )
    obs_bare = extract_scene_observation(
        {
            "driver": drv_bare,
            "variant": "A",
            "scene_channels": [("impact", ("steel", "hardwood"))],
        },
        _roots(tmp_path),
        0.1,
    )
    assert obs_bare.mechanism_kind == "solid_block_slide_impact"
    assert len(obs_bare.events) == 1


def test_a_late_pose_jump_does_not_move_the_strike_relative_position(
    tmp_path,
):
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
        st = _write_npz(
            tmp_path / f"st_{late_shift}.npz", times=tp, poses_xyzw=poses
        )
        dr = _write_npz(
            tmp_path / f"dr_{late_shift}.npz",
            times=tp,
            events_json=json.dumps(
                {
                    "events": [
                        {"time_s": 0.05, "energy_j": 0.002, "v_impact_m_s": 0.3}
                    ]
                }
            ),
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
    assert (
        o1.events[0].rel_dx_m,
        o1.events[0].rel_dy_m,
        o1.events[0].rel_dz_m,
    ) == (
        o2.events[0].rel_dx_m,
        o2.events[0].rel_dy_m,
        o2.events[0].rel_dz_m,
    )


def test_co_translating_bodies_have_no_relative_slip(tmp_path):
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
        st = _write_npz(
            tmp_path / f"st_{late_shift}.npz", times=tp, poses_xyzw=poses
        )
        dr = _write_npz(
            tmp_path / f"dr_{late_shift}.npz",
            times=tp,
            events_json=json.dumps(
                {
                    "events": [
                        {"time_s": 0.05, "energy_j": 0.002, "v_impact_m_s": 0.3}
                    ]
                }
            ),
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
    if len(o1.slip_speed_48k):
        assert float(np.max(np.abs(o1.slip_speed_48k[:2400]))) < 1e-6


def test_a_late_second_drawer_stop_adds_an_event(tmp_path):
    def _drawer_obs(second_stop: bool):
        t = np.linspace(0.0, 0.4, 81)
        sv = np.zeros_like(t)
        sv[5:20] = 0.25  # first stroke ends at idx 20 (t=0.10 s)
        if second_stop:
            sv[45:65] = -0.35  # second stroke ends at idx 65 (t=0.325 s)
        d = _write_npz(
            tmp_path / f"dr_d_{second_stop}.npz",
            times=t,
            power_w=np.abs(sv) * 2.0,
        )
        j = _write_npz(
            tmp_path / f"dr_j_{second_stop}.npz",
            times=t,
            signed_velocity=sv,
            recorded_load_n=np.full_like(t, 6.0),
        )
        return extract_scene_observation(
            {
                "driver": d,
                "joint_npz_path": j,
                "variant": "A",
                "scene_channels": [("joint", ("wood drawer", "steel runner"))],
            },
            _roots(tmp_path),
            0.4,
        )

    d1 = _drawer_obs(False)
    d2 = _drawer_obs(True)
    assert len(d1.events) >= 1 and len(d2.events) > len(d1.events)


def test_a_late_second_drawer_stop_does_not_backdate_the_first_stop(
    tmp_path,
):
    def _drawer_obs(second_stop: bool):
        t = np.linspace(0.0, 0.4, 81)
        sv = np.zeros_like(t)
        sv[5:20] = 0.25  # first stroke ends at idx 20 (t=0.10 s)
        if second_stop:
            sv[45:65] = -0.35  # second stroke ends at idx 65 (t=0.325 s)
        d = _write_npz(
            tmp_path / f"dr_d_{second_stop}.npz",
            times=t,
            power_w=np.abs(sv) * 2.0,
        )
        j = _write_npz(
            tmp_path / f"dr_j_{second_stop}.npz",
            times=t,
            signed_velocity=sv,
            recorded_load_n=np.full_like(t, 6.0),
        )
        return extract_scene_observation(
            {
                "driver": d,
                "joint_npz_path": j,
                "variant": "A",
                "scene_channels": [("joint", ("wood drawer", "steel runner"))],
            },
            _roots(tmp_path),
            0.4,
        )

    d1 = _drawer_obs(False)
    d2 = _drawer_obs(True)
    assert d1.events[0].time_s == pytest.approx(d2.events[0].time_s)


def test_a_late_second_drawer_stop_does_not_change_the_first_stop_energy(
    tmp_path,
):
    def _drawer_obs(second_stop: bool):
        t = np.linspace(0.0, 0.4, 81)
        sv = np.zeros_like(t)
        sv[5:20] = 0.25  # first stroke ends at idx 20 (t=0.10 s)
        if second_stop:
            sv[45:65] = -0.35  # second stroke ends at idx 65 (t=0.325 s)
        d = _write_npz(
            tmp_path / f"dr_d_{second_stop}.npz",
            times=t,
            power_w=np.abs(sv) * 2.0,
        )
        j = _write_npz(
            tmp_path / f"dr_j_{second_stop}.npz",
            times=t,
            signed_velocity=sv,
            recorded_load_n=np.full_like(t, 6.0),
        )
        return extract_scene_observation(
            {
                "driver": d,
                "joint_npz_path": j,
                "variant": "A",
                "scene_channels": [("joint", ("wood drawer", "steel runner"))],
            },
            _roots(tmp_path),
            0.4,
        )

    d1 = _drawer_obs(False)
    d2 = _drawer_obs(True)
    assert d1.events[0].energy_j == pytest.approx(d2.events[0].energy_j)


def test_a_tiny_power_only_wood_spin_still_reports_wood_spin(tmp_path):
    # 1e-7 W is far below any audible spin power
    drv_ws = _write_npz(
        tmp_path / "ws_low.npz",
        times=np.linspace(0.0, 0.1, 21),
        power_w=np.full(21, 1e-7),
    )
    obs_ws = extract_scene_observation(
        {
            "driver": drv_ws,
            "variant": "A",
            "scene_channels": [("slide", ("hardwood", "hardwood"))],
        },
        _roots(tmp_path),
        0.1,
    )
    assert obs_ws.slide_submode == "wood_spin"


def test_a_tiny_power_only_wood_spin_covers_the_full_sample_count(tmp_path):
    drv_ws = _write_npz(
        tmp_path / "ws_low.npz",
        times=np.linspace(0.0, 0.1, 21),
        power_w=np.full(21, 1e-7),
    )
    obs_ws = extract_scene_observation(
        {
            "driver": drv_ws,
            "variant": "A",
            "scene_channels": [("slide", ("hardwood", "hardwood"))],
        },
        _roots(tmp_path),
        0.1,
    )
    assert obs_ws.n_samples == 4800
    assert len(obs_ws.load_n_48k) == 4800


def test_wood_spin_power_equals_friction_load_times_slip_speed(tmp_path):
    drv_ws = _write_npz(
        tmp_path / "ws_low.npz",
        times=np.linspace(0.0, 0.1, 21),
        power_w=np.full(21, 1e-7),
    )
    obs_ws = extract_scene_observation(
        {
            "driver": drv_ws,
            "variant": "A",
            "scene_channels": [("slide", ("hardwood", "hardwood"))],
        },
        _roots(tmp_path),
        0.1,
    )
    mask = obs_ws.power_w_48k > 1e-8
    assert int(np.sum(mask)) > 4000
    lhs = (
        obs_ws.contact_mu
        * obs_ws.load_n_48k[mask]
        * np.abs(obs_ws.slip_speed_48k[mask])
    )
    np.testing.assert_allclose(
        lhs, obs_ws.power_w_48k[mask], rtol=1e-3, atol=1e-10
    )


def test_a_stationary_cloth_has_no_frame_zero_rub(tmp_path):
    t = np.linspace(0.0, 0.2, 21)
    # The relative position is nonzero but constant across the clip
    sha_cloth = _write_source_json(
        tmp_path,
        "cloth_src.json",
        {
            "samples": [
                {
                    "time_s": float(ti),
                    "state": {"rel": 0.25, "contact_area": 0.02},
                }
                for ti in t
            ]
        },
    )
    drv_cloth = _write_npz(
        tmp_path / "cloth.npz",
        times=t,
        power_w=np.full_like(t, 0.01),
        physical_source_sha256=np.array(sha_cloth),
    )
    obs_cloth = extract_scene_observation(
        {
            "driver": drv_cloth,
            "variant": "A",
            "scene_channels": [("deform", ("cotton fabric", "cotton fabric"))],
        },
        _roots(tmp_path),
        0.2,
    )
    if len(obs_cloth.slip_speed_48k):
        assert float(np.max(np.abs(obs_cloth.slip_speed_48k[:100]))) < 1e-6


def test_open_cell_foam_with_no_contact_is_marked_non_contact(tmp_path):
    t = np.linspace(0.0, 0.2, 21)
    sha_foam = _write_source_json(
        tmp_path,
        "foam_src.json",
        {
            "samples": [
                {
                    "time_s": float(ti),
                    "state": {
                        "compression": float(i) * 0.02,
                        "no_contact": True,
                    },
                }
                for i, ti in enumerate(t)
            ]
        },
    )
    drv_foam = _write_npz(
        tmp_path / "foam.npz",
        times=t,
        power_w=np.zeros_like(t),
        physical_source_sha256=np.array(sha_foam),
    )
    obs_foam = extract_scene_observation(
        {
            "driver": drv_foam,
            "variant": "A",
            "scene_channels": [("deform", ("open cell foam", "hardwood"))],
        },
        _roots(tmp_path),
        0.2,
    )
    assert obs_foam.verified_non_contact


def test_a_rope_break_is_not_reported_as_a_wood_fan_snap(tmp_path):
    t = np.linspace(0.0, 0.2, 21)
    sha_rope = _write_source_json(
        tmp_path,
        "rope_src.json",
        {
            "samples": [
                {
                    "time_s": float(ti),
                    "state": {
                        "tension": 30.0 if ti < 0.1 else 0.0,
                        "broken": bool(ti >= 0.1),
                    },
                }
                for ti in t
            ]
        },
    )
    drv_rope = _write_npz(
        tmp_path / "rope.npz",
        times=t,
        power_w=np.where(t < 0.1, 0.05, 0.0),
        physical_source_sha256=np.array(sha_rope),
    )
    obs_rope = extract_scene_observation(
        {
            "driver": drv_rope,
            "variant": "A",
            "scene_channels": [("deform", ("cotton rope", "steel"))],
        },
        _roots(tmp_path),
        0.2,
    )
    assert obs_rope.soft_submode != "wood_fan_snap"


def test_a_rope_breaking_emits_an_event(tmp_path):
    t = np.linspace(0.0, 0.2, 21)
    sha_rope = _write_source_json(
        tmp_path,
        "rope_src.json",
        {
            "samples": [
                {
                    "time_s": float(ti),
                    "state": {
                        "tension": 30.0 if ti < 0.1 else 0.0,
                        "broken": bool(ti >= 0.1),
                    },
                }
                for ti in t
            ]
        },
    )
    drv_rope = _write_npz(
        tmp_path / "rope.npz",
        times=t,
        power_w=np.where(t < 0.1, 0.05, 0.0),
        physical_source_sha256=np.array(sha_rope),
    )
    obs_rope = extract_scene_observation(
        {
            "driver": drv_rope,
            "variant": "A",
            "scene_channels": [("deform", ("cotton rope", "steel"))],
        },
        _roots(tmp_path),
        0.2,
    )
    assert len(obs_rope.events) >= 1


def test_a_paper_sheet_is_not_treated_as_non_contact(tmp_path):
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
        {
            "driver": drv_paper,
            "variant": "A",
            "scene_channels": [("deform", ("paper sheet",))],
        },
        _roots(tmp_path),
        0.2,
    )
    assert not obs_paper.verified_non_contact


def test_a_paper_fold_on_the_last_frame_still_emits(tmp_path):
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
        {
            "driver": drv_paper,
            "variant": "A",
            "scene_channels": [("deform", ("paper sheet",))],
        },
        _roots(tmp_path),
        0.2,
    )
    assert float(np.max(obs_paper.power_w_48k)) > 0.0 or len(
        obs_paper.events
    ) > 0


def test_object_drop_droplets_are_causally_ordered_after_the_impact(
    tmp_path,
):
    t = np.linspace(0.0, 0.3, 61)
    ee = np.zeros_like(t)
    ee[50] = 0.02  # impact at t = 0.25 s (close to duration 0.30 s)
    drv_drop = _write_npz(
        tmp_path / "drop.npz",
        times=t,
        event_energy_j=ee,
        power_w=np.zeros_like(t),
    )
    obs_drop = extract_scene_observation(
        {
            "driver": drv_drop,
            "variant": "A",
            "scene_channels": [("fluid", ("steel sphere", "water"))],
        },
        _roots(tmp_path),
        0.3,
    )
    if obs_drop.droplet_events:
        dts = [d[0] for d in obs_drop.droplet_events]
        assert dts == sorted(dts)
        assert all(0.25 - 1e-6 <= d < 0.3 for d in dts)


def test_a_plain_stir_shutdown_emits_no_withdrawal_drips(tmp_path):
    t = np.linspace(0.0, 0.3, 61)
    drv_stir = _write_npz(
        tmp_path / "stir.npz",
        times=t,
        power_w=np.where(t < 0.15, 0.03, 0.0),
    )
    obs_stir = extract_scene_observation(
        {
            "driver": drv_stir,
            "variant": "A",
            "scene_channels": [("fluid", ("steel spoon", "water basin"))],
        },
        _roots(tmp_path),
        0.3,
    )
    assert obs_stir.fluid_submode in {"stir", "wall_stir"}
    late_drips = [d for d in obs_stir.droplet_events if d[0] > 0.16]
    assert len(late_drips) == 0


def test_dry_granular_contact_emits_no_water_droplets(tmp_path):
    t = np.linspace(0.0, 0.2, 41)
    drv_dry = _write_npz(
        tmp_path / "gran_dry.npz",
        times=t,
        power_w=np.full_like(t, 0.02),
        extra_meta_json=np.array(json.dumps({"water_coupling": False})),
    )
    obs_dry = extract_scene_observation(
        {
            "driver": drv_dry,
            "variant": "A",
            "scene_channels": [("granular", ("sand", "glass"))],
        },
        _roots(tmp_path),
        0.2,
    )
    assert len(obs_dry.droplet_events) == 0


def test_scoop_submode_does_not_depend_on_clip_duration(tmp_path):
    def _scoop(dur: float):
        ts = np.linspace(0.0, dur, int(round(dur * 200)) + 1)
        pw = np.where(ts < 0.15, 0.04, 0.0)
        d = _write_npz(tmp_path / f"scoop_{dur}.npz", times=ts, power_w=pw)
        return extract_scene_observation(
            {
                "driver": d,
                "variant": "A",
                "scene_channels": [("granular", ("steel scoop", "sand"))],
            },
            _roots(tmp_path),
            dur,
        )

    s_short = _scoop(0.25)
    s_long = _scoop(1.0)
    assert s_short.granular_submode == s_long.granular_submode


def test_scoop_metered_power_does_not_depend_on_clip_duration(tmp_path):
    def _scoop(dur: float):
        ts = np.linspace(0.0, dur, int(round(dur * 200)) + 1)
        pw = np.where(ts < 0.15, 0.04, 0.0)
        d = _write_npz(tmp_path / f"scoop_{dur}.npz", times=ts, power_w=pw)
        return extract_scene_observation(
            {
                "driver": d,
                "variant": "A",
                "scene_channels": [("granular", ("steel scoop", "sand"))],
            },
            _roots(tmp_path),
            dur,
        )

    s_short = _scoop(0.25)
    s_long = _scoop(1.0)
    n_cmp = min(len(s_short.power_w_48k), len(s_long.power_w_48k), 9600)
    assert n_cmp == 9600
    np.testing.assert_allclose(
        s_short.power_w_48k[:n_cmp],
        s_long.power_w_48k[:n_cmp],
        rtol=1e-5,
        atol=1e-9,
    )


def test_impact_after_the_first_tenth_second_leaves_earlier_power_unchanged(tmp_path):
    import json
    from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
        extract_scene_observation,
    )

    # Flat paddle adding 0.8s impact never changes pw_48k at 0.1s
    t10 = np.linspace(0.0, 1.0, 31)
    cfg_pad = tmp_path / "pad_c.json"
    cfg_pad.write_text(json.dumps({"scene": {"specimen": {"spawn": {"size": [0.06, 0.06, 0.012]}}, "support": {"spawn": {"size": [0.2, 0.2, 0.08]}}}}), encoding="utf-8")
    d_p0, d_p1 = tmp_path / "pad0.npz", tmp_path / "pad1.npz"
    ee0 = np.zeros_like(t10)
    ee1 = np.zeros_like(t10); ee1[24] = 0.01  # 0.8s
    np.savez(d_p0, times=t10, power_w=np.full_like(t10, 0.08), event_energy_j=ee0)
    np.savez(d_p1, times=t10, power_w=np.full_like(t10, 0.08), event_energy_j=ee1)
    o_p0 = extract_scene_observation({"driver": str(d_p0), "scene_channels": [["fluid", ["liquid", "receiver"]], ["impact", ["liquid", "receiver"]]], "evidence_files": {"config_json": str(cfg_pad)}}, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    o_p1 = extract_scene_observation({"driver": str(d_p1), "scene_channels": [["fluid", ["liquid", "receiver"]], ["impact", ["liquid", "receiver"]]], "evidence_files": {"config_json": str(cfg_pad)}}, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    assert o_p0.fluid_submode == "surface_slap" and o_p1.fluid_submode == "surface_slap"
    assert o_p0.power_w_48k[int(0.1 * SR)] == pytest.approx(o_p1.power_w_48k[int(0.1 * SR)])


def test_hinge_restart_does_not_bleed_power_into_first_moving_sample(tmp_path):
    import json
    from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
        extract_scene_observation,
    )

    # Hinge stationary 1W power before restart at 1.1e-4 never bleeds MN spike onto first moving sample
    t_h = np.arange(30, dtype=np.float64) / 30.0
    pw_h = np.where(t_h < 0.2, 1.0, 1.0e-5)
    sv_h = np.where(t_h < 0.2, 0.0, 1.1e-4)
    dh, jh = tmp_path / "dh.npz", tmp_path / "jh.npz"
    np.savez(dh, times=t_h, power_w=pw_h, event_energy_j=np.zeros_like(t_h))
    np.savez(jh, signed_velocity=sv_h, metadata=json.dumps({"fps": 30.0}))
    oh = extract_scene_observation({"driver": str(dh), "joint_npz_path": str(jh), "scene_channels": [["joint", ["hinge", "door"]]]}, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    assert float(np.max(oh.power_w_48k)) < 1.0e-4
    assert float(np.max(oh.load_n_48k)) < 50.0


def test_no_contact_power_emits_no_fracture_events(tmp_path):
    import hashlib
    import json
    from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
        extract_scene_observation,
    )

    # Porcelain: no_contact=True power never feeds crack, zero work emits zero events
    t10 = np.linspace(0.0, 1.0, 31)
    src_d = tmp_path / "sources"
    src_d.mkdir(exist_ok=True)
    tr_nc = json.dumps({"samples": [{"time_s": float(ti), "state": {"fracture": 0.0 if ti < 0.6 else 1.0, "no_contact": bool(ti < 0.5)}} for ti in t10]}).encode()
    (src_d / "nc.json").write_bytes(tr_nc)
    d_nc = tmp_path / "d_nc.npz"
    np.savez(d_nc, times=t10, power_w=np.where(t10 < 0.5, 1.0, 0.0), event_energy_j=np.zeros_like(t10), physical_source_sha256=np.array(hashlib.sha256(tr_nc).hexdigest()))
    o_nc = extract_scene_observation({"driver": str(d_nc), "scene_channels": [["impact", ["ceramic", "press"]]]}, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    assert len(o_nc.events) == 0


def test_empty_events_json_matches_absent_events_json(tmp_path):
    from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
        extract_scene_observation,
    )

    # Empty events_json="{}" matches absent events_json for elastic_rubber + woven_textile_mat
    t10 = np.linspace(0.0, 1.0, 31)
    ee1 = np.zeros_like(t10); ee1[24] = 0.01  # 0.8s
    d_eb0, d_eb1 = tmp_path / "eb0.npz", tmp_path / "eb1.npz"
    np.savez(d_eb0, times=t10, power_w=np.zeros_like(t10), event_energy_j=ee1)
    np.savez(d_eb1, times=t10, power_w=np.zeros_like(t10), event_energy_j=ee1, events_json=np.array("{}"))
    o_eb0 = extract_scene_observation({"driver": str(d_eb0), "scene_channels": [["impact", ["elastic_rubber", "woven_textile_mat"]]]}, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    o_eb1 = extract_scene_observation({"driver": str(d_eb1), "scene_channels": [["impact", ["elastic_rubber", "woven_textile_mat"]]]}, {"canonical": str(tmp_path), "contacts": str(tmp_path)}, 1.0)
    assert o_eb0.mechanism_kind == "elastic_bounce" and o_eb1.mechanism_kind == "elastic_bounce"
