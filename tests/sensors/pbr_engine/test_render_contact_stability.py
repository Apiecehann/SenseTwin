"""Contact causality and slide stability."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from physical_fixtures import observation, renderer as renderer


def test_high_stiffness_guided_slide_stays_stable(renderer):
    # High contact stiffness must not push the guided slide into divergence.
    n = 4800
    obs = CausalSceneObservation(
        "planar_guided_slide",
        0.1,
        n,
        42,
        primary_material="steel",
        secondary_material="steel",
        slide_submode="planar",
        primary_shape="solid_block",
        secondary_shape="flat_plate",
        primary_dims_m=(0.04, 0.04, 0.02),
        secondary_dims_m=(0.08, 0.064, 0.003),
        specimen_dims_m=(0.04, 0.04, 0.02),
        support_dims_m=(0.08, 0.064, 0.003),
        mass_kg=0.25,
        target_mass_kg=0.12,
        contact_kd=32000.0,
        contact_mu=0.2,
        scene_bodies={
            "specimen": {"dims_m": (0.04, 0.04, 0.02)},
            "support": {"dims_m": (0.08, 0.064, 0.003)},
        },
        load_n_48k=np.ones(n),
        slip_speed_48k=np.full(n, 0.1),
    )
    y, _ = renderer.render_stream_window(obs)
    assert np.all(np.isfinite(y))
    assert float(np.max(np.abs(y))) > 0.0


def _pure_slip_observation():
    """A glass sphere slipping on hardwood with no centre travel."""
    n = 4800
    return CausalSceneObservation(
        "solid_sphere_roll_collide",
        0.1,
        n,
        7,
        primary_material="glass",
        secondary_material="hardwood",
        mass_kg=0.05,
        rolling_radius_m=0.02,
        contact_mu=0.25,
        load_n_48k=np.ones(n),
        travel_speed_48k=np.zeros(n),
        slip_speed_48k=np.full(n, 0.2),
    )


def _slip_only():
    """Pure slip with no continuous power channel at all."""
    return _pure_slip_observation(), 1.0e-5


def _slip_with_power_channel():
    """Pure slip while a continuous power channel is also active."""
    obs = _pure_slip_observation()
    return replace(obs, power_w_48k=np.full(4800, 0.05)), 1.0e-4


@pytest.mark.parametrize(
    "case",
    [_slip_only, _slip_with_power_channel],
    ids=["slip-only", "with-power-channel"],
)
def test_pure_slip_rolling_contact_is_not_silenced(renderer, case):
    # Slip alone must radiate when the sphere has no center travel.
    obs, peak_floor = case()
    y, _ = renderer.render_stream_window(obs)
    assert np.all(np.isfinite(y)) and float(np.max(np.abs(y))) > peak_floor


def test_late_strike_preserves_earlier_samples(renderer):
    # A strike added at 70 ms must not change samples before 69 ms.
    obs_base = observation(
        "wood",
        points=[(-0.0002, 0.0, 0.04)],
        mass_kg=0.318086,
        target_mass_kg=0.44928,
        energy=0.0029426,
        velocity=0.04001,
        primary_shape="solid_cylinder",
        secondary_shape="flat_plate",
        primary_dims_m=(0.025, 0.06, 0.025),
        secondary_dims_m=(0.24, 0.16, 0.018),
        support_boundary_b="rail_supported",
        support_table_material="hardwood",
        table_dims_m=(1.2, 0.8, 0.05),
        primary_geometry_basis="physical_spec",
        secondary_geometry_basis="physical_spec",
        support_flexural_modulus_pa=1.2e9,
        rail_spacing_m=0.17,
        rail_radius_m=0.008,
        fixture_mass_kg=4.87,
        fixture_footprint_m=(0.3, 0.23),
        fixture_thickness_m=0.008,
        fixture_offset_m=(0.0, 0.1),
        reduced_contact_radius_m=0.018,
    )
    ev0 = replace(obs_base.events[0], time_s=0.012)
    hold = ContactRecord.sustained(0.070, 0.0035, 19.53, 2.45e-6)
    ev1 = replace(
        ev0, time_s=0.070, contact=ContactRecord.measured(0.070, (), (hold,))
    )
    o_free = replace(
        obs_base,
        primary_material="aluminum",
        secondary_material="hardwood",
        events=[ev0],
    )
    o_both = replace(o_free, events=[ev0, ev1])
    y_free, _ = renderer.render_stream_window(o_free)
    y_both, _ = renderer.render_stream_window(o_both)
    cut = int(0.069 * SR)
    np.testing.assert_allclose(
        y_free[:cut], y_both[:cut], atol=1.0e-6, rtol=1.0e-5
    )


def _seam_observation(mu_pair):
    """Two panels with separate friction coefficients."""
    n = 4800
    return CausalSceneObservation(
        "planar_guided_slide",
        0.1,
        n,
        7,
        slide_submode="seam_cross",
        primary_material="hardwood",
        secondary_material="hardwood",
        specimen_dims_m=(0.06, 0.04, 0.02),
        support_dims_m=(0.30, 0.16, 0.015),
        mass_kg=0.2,
        contact_mu=mu_pair[0],
        load_n_48k=np.full(n, 10.0),
        slip_speed_48k=np.full(n, 0.2),
        seam_panel_materials=("hardwood", "aluminum"),
        seam_panel_mu=mu_pair,
        seam_state_48k=np.r_[
            np.zeros(n // 2, dtype=np.int8), np.ones(n // 2, dtype=np.int8)
        ],
    )


def test_seam_panels_use_their_own_friction(renderer):
    n = 4800
    y_35_0, _ = renderer.render_stream_window(_seam_observation((0.35, 0.0)))
    y_0_35, _ = renderer.render_stream_window(_seam_observation((0.0, 0.35)))
    # After 25 ms the first tail decays. A frictionless panel stays silent.
    assert float(np.sqrt(np.mean(y_35_0[n // 2 + 1200 :] ** 2))) < 1.0e-6
    assert float(np.sqrt(np.mean(y_0_35[n // 2 + 1200 :] ** 2))) > 1.0e-3
