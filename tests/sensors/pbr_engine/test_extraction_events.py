"""Event ordering and routing when seams, joints, and impacts interact."""
import numpy as np

from extraction_fixtures import _roots, _write_npz
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)


def test_seam_state_steps_at_the_crossing(tmp_path):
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
    # The prefix before t=0.20 s (sample 9600) must be identical either way
    np.testing.assert_array_equal(
        o_no.seam_state_48k[:9000], o_yes.seam_state_48k[:9000]
    )


def test_zero_driver_power_fabricates_no_aux_power(tmp_path):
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


def test_empty_events_json_keeps_joint_routing(tmp_path):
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


def test_bare_impact_driver_routes_to_rigid_impact(tmp_path):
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
