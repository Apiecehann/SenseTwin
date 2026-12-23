"""Modal, joint and fracture stability."""

from dataclasses import replace
import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine import distributed_contact as dc
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from physical_fixtures import renderer as renderer


def test_modal_impact_radiation_stays_passive():
    wood = resolve_si_material("hardwood")
    thin = BodyGeometrySpec(
        wood.name,
        "flat_plate",
        wood.density_kg_m3 * 0.23 * 0.18 * 0.0001,
        (0.23, 0.18, 0.0001),
        0.0001,
    )
    bk = compile_body_resonator(wood, thin)
    ev_thin = DiscreteStrikeEvent(0.01, 1.0e-5, tau_c_s=0.0003)
    y_thin = PBRPhysicalRenderer._render_modal_impacts(
        bk, [ev_thin], SR, 1.0, wood, wood
    )
    e_rad = 4.0 * math.pi * float(np.sum(y_thin**2)) / (SR * AIR_IMPEDANCE)
    # Radiation stays within 15% of the 1.0e-5 J strike energy.
    assert e_rad <= 1.0e-5 * 1.15


def test_zero_pickup_row_removes_second_event():
    wood = resolve_si_material("hardwood")
    bk1 = ModalBank(
        np.array([500.0]),
        np.array([0.05]),
        np.array([0.1]),
        np.array([1.0]),
        np.array([[1.0], [0.0]]),
        ("m",),
        np.array([0.01]),
    )
    y_rows = PBRPhysicalRenderer._render_modal_impacts(
        bk1,
        [DiscreteStrikeEvent(0.01, 1e-4), DiscreteStrikeEvent(0.05, 1e-4)],
        4800,
        0.1,
        wood,
        wood,
        include_direct=False,
    )
    y_first_only = PBRPhysicalRenderer._render_modal_impacts(
        bk1,
        [DiscreteStrikeEvent(0.01, 1e-4)],
        4800,
        0.1,
        wood,
        wood,
        include_direct=False,
    )
    np.testing.assert_allclose(y_rows, y_first_only, atol=1.0e-12)


def test_event_before_clip_window_is_rejected():
    wood = resolve_si_material("hardwood")
    bk1 = ModalBank(
        np.array([500.0]),
        np.array([0.05]),
        np.array([0.1]),
        np.array([1.0]),
        np.array([[1.0], [0.0]]),
        ("m",),
        np.array([0.01]),
    )
    y_pre = PBRPhysicalRenderer._render_modal_impacts(
        bk1, [DiscreteStrikeEvent(-0.25 / SR, 1e-3)], 480, 0.1, wood, wood
    )
    assert float(np.max(np.abs(y_pre))) == 0.0


def test_wood_drawer_keeps_float32_headroom(renderer):
    n_d = 4800
    obs_dr = CausalSceneObservation(
        "joint_lugre_and_seal",
        0.1,
        n_d,
        11,
        joint_submode="wood_drawer",
        primary_material="hardwood",
        secondary_material="hardwood",
        specimen_dims_m=(0.3, 0.25, 0.1),
        mass_kg=1.0,
        contact_mu=0.35,
        load_n_48k=np.full(n_d, 100.0),
        slip_speed_48k=np.full(n_d, 0.12),
    )
    y_dr, _ = renderer.render_stream_window(obs_dr)
    # Full scale is 1.0; the drawer keeps its peak below 0.96 in float32.
    assert y_dr.dtype == np.float32
    assert GLOBAL_MIC_GAIN * np.max(abs(y_dr)) < 0.96


def test_contact_geometry_uses_declared_shapes():
    obs_geo = CausalSceneObservation(
        "open_vessel_chime",
        0.1,
        4800,
        1,
        primary_material="steel",
        secondary_material="aluminum",
        primary_shape="solid_sphere",
        secondary_shape="open_cyl_vessel",
        primary_radius_m=0.02,
        mass_kg=0.1,
        secondary_dims_m=(0.04, 0.10, 0.002),
        secondary_is_static=True,
        target_mass_kg=None,
    )
    a_g, b_g, _ = PBRPhysicalRenderer._contact_geometry(obs_geo)
    assert a_g.dims_m == pytest.approx((0.02, 0.02, 0.02))
    assert b_g.is_static is True


def test_lugre_handles_degenerate_input(renderer):
    # Mismatched modal or control lengths are rejected before the native call.
    with pytest.raises(ValueError):
        renderer._call_lugre_c(
            [500.0, 900.0],
            [0.05],
            [0.1],
            [1.0],
            "steel",
            np.zeros(10),
            np.zeros(10),
            1,
            0.2,
        )
    with pytest.raises(ValueError):
        renderer._call_lugre_c(
            [500.0],
            [0.05],
            [0.1],
            [1.0],
            "steel",
            np.zeros(10),
            np.zeros(8),
            1,
            0.2,
        )
    # Exact mu=0 returns silence.
    z_out = renderer._call_lugre_c(
        [800.0],
        [0.02],
        [0.01],
        [1.0],
        "steel",
        np.full(480, 0.1),
        np.ones(480),
        1,
        0.0,
    )
    assert float(np.max(np.abs(z_out))) == 0.0


def test_ultrasonic_cantilever_retains_release_front(renderer):
    obs_cant = CausalSceneObservation(
        "joint_lugre_and_seal",
        0.1,
        4800,
        1,
        joint_submode="cantilever_pluck",
        primary_material="steel",
        secondary_material="hardwood",
        beam_dims_m=(0.01, 0.008, 0.007),
        mass_kg=0.004,
        events=[DiscreteStrikeEvent(0.01, 0.01)],
    )
    y_cant, meta_c = renderer.render_stream_window(obs_cant)
    # Euler-Bernoulli roots satisfy cos(beta)*cosh(beta) = -1.
    steel = resolve_si_material("steel")
    hz = np.asarray(meta_c["modes_hz"])
    assert len(hz) >= 4
    assert np.all(hz > SR / 2)
    scale = 0.007 * math.sqrt(steel.youngs_pa / (12 * steel.density_kg_m3))
    beta = 0.01 * np.sqrt(2 * np.pi * hz / scale)
    np.testing.assert_array_equal(np.floor(beta / np.pi), np.arange(len(hz)))
    np.testing.assert_allclose(np.cos(beta), -1 / np.cosh(beta), atol=1e-12)
    assert float(np.max(np.abs(y_cant))) > 1.0e-4


def test_narrowband_filter_stays_unit_energy():
    # A 1 Hz band around 1 kHz must stay at unit energy (0 dB).
    imp = np.zeros(8 * SR)
    imp[0] = 1.0
    h_nb = dc.band_filter(imp, (1000.0, 1001.0), SR)
    gain_db = 20.0 * math.log10(float(np.linalg.norm(h_nb)))
    assert abs(gain_db) < 0.2


def test_driven_modes_have_zero_dc_bias():
    bk_dc = ModalBank(
        np.array([100.0]),
        np.array([0.01]),
        np.array([0.1]),
        np.array([1.0]),
        np.array([[1.0]]),
        ("m",),
        np.array([0.05]),
    )
    imp_s = np.zeros(4800)
    imp_s[0] = 1.0
    y_dm = dc.driven_modes(imp_s, bk_dc, SR)
    assert abs(float(np.sum(y_dm)) / SR) < 1.0e-4


def test_cardboard_tear_differs_from_paper(renderer):
    n = 4800
    obs_pap = CausalSceneObservation(
        "soft_deform_fracture",
        0.1,
        n,
        7,
        soft_submode="paper_tear",
        primary_material="paper",
        power_w_48k=np.full(n, 0.008),
    )
    obs_crd = replace(obs_pap, primary_material="cardboard")
    y_pap, _ = renderer.render_stream_window(obs_pap)
    y_crd, _ = renderer.render_stream_window(obs_crd)
    assert not np.allclose(y_pap, y_crd)


def test_low_power_open_cell_foam_is_not_silenced(renderer):
    # Zero slip speed must not gate the foam's 0.02 W dissipation.
    n = 4800
    obs_foam = CausalSceneObservation(
        "soft_deform_fracture",
        0.1,
        n,
        3,
        soft_submode="open_cell_foam",
        primary_material="open_cell_foam",
        secondary_material="hardwood",
        power_w_48k=np.full(n, 0.02),
        slip_speed_48k=np.zeros(n),
    )
    y_foam, _ = renderer.render_stream_window(obs_foam)
    assert float(np.max(np.abs(y_foam))) > 1.0e-3


def test_coincident_strike_split_preserves_energy(renderer):
    # Two half-energy coincident strikes must match one full strike.
    n = 4800
    o1 = CausalSceneObservation(
        "soft_deform_fracture",
        0.1,
        n,
        5,
        soft_submode="adhesive_peel",
        events=[DiscreteStrikeEvent(0.02, 1.0e-5)],
    )
    o2 = replace(
        o1,
        events=[
            DiscreteStrikeEvent(0.02, 5.0e-6),
            DiscreteStrikeEvent(0.02, 5.0e-6),
        ],
    )
    y1, _ = renderer.render_stream_window(o1)
    y2, _ = renderer.render_stream_window(o2)
    np.testing.assert_allclose(y1, y2, rtol=1.0e-5, atol=1.0e-7)
