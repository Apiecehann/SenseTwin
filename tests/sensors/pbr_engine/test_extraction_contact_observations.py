"""Pose, motion, and physical-source observations from contact extraction."""
import json

import numpy as np
import pytest

from extraction_fixtures import _roots, _write_npz, _write_source_json
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)


def test_late_pose_jump_keeps_strike_offset(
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


def test_co_translating_bodies_have_no_slip(tmp_path):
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


def test_second_drawer_stop_is_additive(tmp_path):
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
    assert d1.events[0].time_s == pytest.approx(d2.events[0].time_s)
    assert d1.events[0].energy_j == pytest.approx(d2.events[0].energy_j)


def test_tiny_power_reports_wood_spin(tmp_path):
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


def test_tiny_power_wood_spin_covers_the_full_clip(tmp_path):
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


def test_wood_spin_power_is_friction_load_times_slip(tmp_path):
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


def test_stationary_cloth_has_no_frame_zero_rub(tmp_path):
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


def test_open_cell_foam_without_contact_is_non_contact(tmp_path):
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
