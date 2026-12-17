"""Contact receivers and material/extraction contracts."""
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import numpy as np
import pytest
from sensetwin.sensors.audio.pbr_engine.physics.impact import CompiledContact, CompiledImpactPlan
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.contact import ContactLaw
from sensetwin.sensors.audio.pbr_engine.extraction.extract import extract_scene_observation
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.renderer import PBRPhysicalRenderer
from sensetwin.sensors.audio.pbr_engine.presets import MATERIAL_PRESETS
from sensetwin.sensors.audio.pbr_engine.si_materials import SI_MATERIALS, resolve_si_material as material
from sensetwin.sensors.audio.pbr_engine import loaded_contact as lc
from reference_kernel import _modal_reference
from physical_fixtures import (
    MECHANISMS,
    ROOT,
    canary_observations,
    compile_obs,
    observation,
    renderer,
    _body_order_pair,
    _contact_order,
    _later_seated_pair,
    _table_amp,
    _trailing_pulse_padding,
)


def test_render_dispatch_routes_to_rigid_contact(monkeypatch):
    routes = {
        "curved_track_roll": "_render_principled_rigid_contact",
        "solid_block_slide_impact": "_render_principled_rigid_contact",
        "hollow_vessel_nesting": "_render_principled_rigid_contact",
        "elastic_bounce": "_render_principled_rigid_contact",
        "open_vessel_chime": "_render_principled_rigid_contact",
        "hollow_box_lid_tap": "_render_principled_rigid_contact",
        "solid_sphere_roll_collide": "_render_principled_rigid_contact",
        "heavy_disc_precession": "_render_principled_rigid_contact",
        "planar_guided_slide": "_render_principled_rigid_contact",
        "joint_lugre_and_seal": "_render_joint_lugre_and_seal",
        "soft_deform_fracture": "_render_soft_deform_fracture",
        "fluid_basin_stir": "_render_fluid_basin_stir",
        "granular_flow": "_render_granular_flow",
        "assembly_impact": "_render_assembly_impact",
        "group_impact": "_render_group_impact",
    }
    assert len(routes) == 15
    renderer = object.__new__(PBRPhysicalRenderer)
    calls = []
    returns = {
        name: (object(), {"handler": name})
        for name in set(routes.values())
    }
    for name, result in returns.items():
        def handle(obs, name=name, result=result):
            calls.append((obs.mechanism_kind, name))
            return result
        monkeypatch.setattr(renderer, name, handle)

    n = 4
    channels = {
        name: np.zeros(n)
        for name in (
            "load_n_48k", "slip_speed_48k", "travel_speed_48k",
            "rail_load_n_48k", "power_w_48k", "seam_fraction_48k",
        )
    }
    obs = SimpleNamespace(
        n_samples=n, verified_non_contact=False, friction_sources=(),
        group_auto_measured=False, **channels,
    )
    for kind, handler in routes.items():
        obs.mechanism_kind = kind
        assert renderer._render_window_mono(obs) is returns[handler]
    assert calls == list(routes.items())


def test_material_presets_resolve_to_si_materials():
    for key in MATERIAL_PRESETS:
        assert material(key) in SI_MATERIALS.values()
    assert material("aluminium") is material("aluminum")
    assert material("wood-hard-1") is material("hardwood")
    assert material("damped_mat") is material("woven_textile_mat")
    assert material("elastic_rubber") != material("vulcanized_rubber")
    assert material("open_cell_foam").contact_modulus_pa == 90000


def test_si_material_knobs_stay_normalized():
    for mat in SI_MATERIALS.values():
        for knob in ("rigidity", "density", "internal_damping", "surface_roughness", "contact_hardness",
                     "shell_hollowness", "porosity_fibrous", "fluid_viscosity", "granular_coarseness"):
            assert 0 <= getattr(mat, knob) <= 1


def test_extraction_preserves_declared_evidence():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp)/"driver.npz"
        events = [{"time_s": .02, "energy_j": .01, "v_impact_m_s": .8}]
        np.savez(path, times=[0., .02], events_json=json.dumps({"events": events}))
        pos = np.zeros((2, 2, 7))
        pos[1, 1, :3] = [.05, -.04, .02]
        states = Path(tmp)/"states.npz"
        np.savez(states, poses_xyzw=pos, fps=50.)
        row = dict(driver=str(path), evidence_files={"states_npz": str(states)})
        for kind, m1, m2 in (MECHANISMS["box"], MECHANISMS["mat"]):
            obs = extract_scene_observation(dict(row, scene_channels=[["impact", [m1, m2]]]),
                                            {"canonical": tmp, "contacts": tmp}, .1)
            assert (obs.mechanism_kind, obs.primary_material, obs.secondary_material) == (kind, m1, m2)
            ev = obs.events[0]
            np.testing.assert_allclose([ev.rel_dx_m, ev.rel_dy_m, ev.rel_r_xy_m, ev.rel_dz_m],
                                       [.05, -.04, math.hypot(.05, .04), .02])
        spec = Path(tmp)/"materials.json"
        spec.write_text(json.dumps({"table": {"material": "wood_hard_1"}}), encoding="utf-8")
        row["evidence_files"]["spec_json"] = str(spec)
        obs = extract_scene_observation(dict(row, scene_channels=[["slide", ["stainless_steel", "stainless_steel"]]]),
                                        {"canonical": tmp, "contacts": tmp}, .1)
        assert (obs.slide_surface_material, obs.table_material) == ("stainless_steel", "hardwood")
        protocol = Path(tmp)/"contact.json"
        protocol.write_text(json.dumps({"protocol": {"contact_meter": "cup rim",
            "contact_materials": {"Support": {"kd": 320}, "SupportMount": {"kd": 640}}}}), encoding="utf-8")
        row["evidence_files"]["variant_json"] = str(protocol)
        obs = extract_scene_observation(dict(row, scene_channels=[["impact", ["aluminum", "steel"]]]),
                                        {"canonical": tmp, "contacts": tmp}, .1)
        assert (obs.contact_kd, obs.mount_damping_ns_m) == (320, 640)


@pytest.mark.parametrize("pair", [_body_order_pair, _later_seated_pair],
                         ids=["body-order", "later-strike"])
def test_table_share_is_invariant(pair):
    first, second = pair()
    np.testing.assert_allclose(_table_amp(first, 0), _table_amp(second, 0), rtol=1.0e-12)


@pytest.mark.parametrize("layout", [_trailing_pulse_padding, _contact_order],
                         ids=["trailing-padding", "contact-order"])
def test_held_receiver_ignores_buffer_layout(layout):
    plan_a, pulse_a, plan_b, pulse_b = layout()
    a1, a2 = np.zeros(2400), np.zeros(2400)
    lc.held_receiver(a1, plan_a, pulse_a, SR)
    lc.held_receiver(a2, plan_b, pulse_b, SR)
    np.testing.assert_allclose(a1, a2, atol=1.0e-12)


def test_quadrature_recurrence_matches_held_receiver():
    bk_q = ModalBank(
        np.array([1000.0]), np.array([0.2]), np.array([1.0]),
        np.array([1j]), np.array([[1.0]]), ("rail_plate",),
        np.array([0.01]),
    )
    c_q = CompiledContact(0.0, 1.0, 1.0, ContactLaw(1e6, 0.0, 1.5, 1e9, 1e-4), 0.0, 0.0, 5000.0, 0.0, ())
    empty_bk = ModalBank(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((1, 0)), (), np.zeros(0))
    plan_q = CompiledImpactPlan(empty_bk, bk_q, (c_q,), 1e-4, punch_mass_kg=1.0)
    imp = np.zeros((1, 8)); imp[0, 0] = float(SR)
    modes_q = np.column_stack((bk_q.frequency_hz, bk_q.rt60_s,
                              bk_q.mass_kg, bk_q.gain_rad))
    y_py = _modal_reference(modes_q, 1, np.array([[1.0]]), np.zeros(64),
                            imp, np.array([0]), 8, 64, SR, np.ones(64),
                            np.array([1.0]))
    y_lc = np.zeros(64)
    lc.held_receiver(y_lc, plan_q, imp, SR)
    # The coupled state step carries the one-sample forcing transient; after
    # it, both implementations must follow the same complex radiation basis.
    correlation = float(np.corrcoef(y_py[8:], y_lc[8:])[0, 1])
    assert correlation > 0.995
    np.testing.assert_allclose(y_py[12], y_lc[12], atol=0.05)
    assert float(np.max(np.abs(y_py))) > 0.0
