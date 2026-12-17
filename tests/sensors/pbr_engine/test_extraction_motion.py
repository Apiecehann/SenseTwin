"""Causal extraction behavior for strikes, sliding, seams, and joints."""
import math

import numpy as np
import pytest

from extraction_fixtures import _roots, _write_npz
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.debounce import (
    causal_debounce_sliding_load,
)
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.physics.strike import (
    resolve_strike_kinematics,
)


def test_strike_events_outside_clip_are_dropped():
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


def test_zero_speed_strike_uses_impact_energy():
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


def test_resolved_strike_has_positive_contact_time():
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
    assert (
        obs.events[0].tau_c_s is not None and obs.events[0].tau_c_s > 0.0
    )


def test_liftoff_gap_resets_sliding_load_debounce():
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


def test_in_place_wood_spin_is_not_silenced(tmp_path):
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


def test_seam_crossing_reports_seam_cross_submode(tmp_path):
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
