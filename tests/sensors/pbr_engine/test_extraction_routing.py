"""Routing an authored observation to the mechanism that renders it."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine import distributed_contact as dc
from sensetwin.sensors.audio.pbr_engine import evidence_geometry as eg
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR


def _resources(tmp_path):
    """The canonical and contact roots a row is extracted against."""
    return {"canonical": str(tmp_path), "contacts": str(tmp_path)}


def test_a_global_contact_kd_does_not_reach_a_pair_without_a_selector(tmp_path):
    drv_foam = tmp_path / "foam_driver.npz"
    t = np.linspace(0.0, 1.0, 31)
    np.savez(drv_foam, times=t, power_w=np.full_like(t, 0.05), event_energy_j=np.zeros_like(t))
    cfg_p = tmp_path / "A_config.json"
    cfg_p.write_text(json.dumps({
        "contact_kd": 320.0,
        "contact_materials": {"*/AudioSupport/*": {"mu": 0.35}},
        "scene": {"specimen": {"spawn": {"size": [0.04, 0.04, 0.06]}}, "support": {"spawn": {"size": [0.2, 0.2, 0.02]}}},
    }), encoding="utf-8")
    row_foam = {
        "driver": str(drv_foam),
        "scene_channels": [["deform", ["open-cell body", "compressing contact"]]],
        "evidence_files": {"config_json": str(cfg_p)},
    }
    obs_foam = extract_scene_observation(row_foam, _resources(tmp_path), 1.0)
    assert obs_foam.soft_submode == "open_cell_foam"
    assert obs_foam.contact_kd is None


def test_ceramic_press_routes_to_porcelain_crush(tmp_path):
    t = np.linspace(0.0, 1.0, 31)
    ee_c = np.zeros_like(t)
    ee_c[10] = 0.01
    ee_c[20] = 0.015
    drv_crush = tmp_path / "crush_driver.npz"
    np.savez(drv_crush, times=t, power_w=np.full_like(t, 0.02), event_energy_j=ee_c)
    row_crush = {"driver": str(drv_crush), "scene_channels": [["impact", ["ceramic", "press"]]]}
    obs_crush = extract_scene_observation(row_crush, _resources(tmp_path), 1.0)
    assert obs_crush.mechanism_kind == "soft_deform_fracture" and obs_crush.soft_submode == "porcelain_crush"


def test_a_steel_block_on_a_bare_basin_routes_to_a_dry_vessel_impact(tmp_path):
    t = np.linspace(0.0, 1.0, 31)
    ee_c = np.zeros_like(t)
    ee_c[10] = 0.01
    ee_c[20] = 0.015
    drv_basin = tmp_path / "basin_driver.npz"
    np.savez(drv_basin, times=t, power_w=np.zeros_like(t), event_energy_j=ee_c)
    row_basin = {"driver": str(drv_basin), "scene_channels": [["impact", ["steel block", "bare basin"]]]}
    obs_basin = extract_scene_observation(row_basin, _resources(tmp_path), 1.0)
    assert obs_basin.mechanism_kind == "solid_block_slide_impact" and obs_basin.secondary_material == "ceramic"


def test_coarse_beads_over_soft_wood_route_to_a_scoop(tmp_path):
    t = np.linspace(0.0, 1.0, 31)
    ee_c = np.zeros_like(t)
    ee_c[10] = 0.01
    ee_c[20] = 0.015
    drv_sc = tmp_path / "scoop_driver.npz"
    np.savez(drv_sc, times=t, power_w=np.full_like(t, 0.1), event_energy_j=ee_c)
    row_sc = {"driver": str(drv_sc), "scene_channels": [["granular", ["wood_soft_2", "wood_soft"]]]}
    obs_sc = extract_scene_observation(row_sc, _resources(tmp_path), 1.0)
    assert obs_sc.mechanism_kind == "granular_flow" and obs_sc.granular_submode == "scoop"


def test_a_vertical_rod_stirs_and_a_flat_paddle_slaps_the_surface(tmp_path):
    t = np.linspace(0.0, 1.0, 31)
    ee_c = np.zeros_like(t)
    ee_c[10] = 0.01
    ee_c[20] = 0.015
    drv_fl = tmp_path / "fl_driver.npz"
    np.savez(drv_fl, times=t, power_w=np.full_like(t, 0.08), event_energy_j=ee_c)
    cfg_rod = tmp_path / "rod_config.json"
    cfg_rod.write_text(json.dumps({"scene": {"specimen": {"spawn": {"size": [0.035, 0.035, 0.14]}}, "support": {"spawn": {"size": [0.19, 0.19, 0.08]}}}}), encoding="utf-8")
    obs_rod = extract_scene_observation(
        {"driver": str(drv_fl), "scene_channels": [["fluid", ["liquid", "receiver"]], ["impact", ["liquid", "receiver"]]], "evidence_files": {"config_json": str(cfg_rod)}},
        _resources(tmp_path), 1.0,
    )
    assert obs_rod.mechanism_kind == "fluid_basin_stir" and obs_rod.fluid_submode == "stir"

    cfg_pad = tmp_path / "pad_config.json"
    cfg_pad.write_text(json.dumps({"scene": {"specimen": {"spawn": {"size": [0.06, 0.06, 0.012]}}, "support": {"spawn": {"size": [0.19, 0.19, 0.08]}}}}), encoding="utf-8")
    obs_pad = extract_scene_observation(
        {"driver": str(drv_fl), "scene_channels": [["fluid", ["liquid", "receiver"]], ["impact", ["liquid", "receiver"]]], "evidence_files": {"config_json": str(cfg_pad)}},
        _resources(tmp_path), 1.0,
    )
    assert obs_pad.mechanism_kind == "fluid_basin_stir" and obs_pad.fluid_submode == "surface_slap"


def test_a_joint_sidecar_reads_its_own_frame_rate(tmp_path):
    n_f = 90  # 3.0 s at 30 fps
    t30 = np.arange(n_f, dtype=np.float64) / 30.0
    sv = np.concatenate([
        np.full(35, -0.10),
        np.full(40, +0.10),
        1.0e-6 * (0.7 ** np.arange(15)),  # the solver's decay tail at rest
    ])
    pw = np.full(n_f, 1.0e-3)
    drv_h = tmp_path / "hinge_driver.npz"
    jnt_h = tmp_path / "hinge_joint.npz"
    np.savez(drv_h, times=t30, power_w=pw, event_energy_j=np.zeros(n_f))
    np.savez(jnt_h, signed_velocity=sv, metadata=json.dumps({"fps": 30.0, "frames": n_f}))
    obs_h = extract_scene_observation(
        {"driver": str(drv_h), "joint_npz_path": str(jnt_h), "scene_channels": [["joint", ["hinge", "door"]]]},
        _resources(tmp_path), 3.0,
    )
    assert obs_h.joint_submode == "hinge"
    # At 2.0 s the closing stroke is still running; read as 60 fps it would have ended at 1.5 s.
    assert abs(obs_h.slip_speed_48k[int(2.0 * SR)]) > 1.0e-4
    # Rest tail at 2.7 s: the hinge is stopped, so the load is zero rather than a solver spike.
    assert obs_h.load_n_48k[int(2.7 * SR)] == 0.0
    assert float(np.max(obs_h.load_n_48k)) < 50.0


def test_a_nested_child_selector_resolves_its_contact_stiffness():
    bodies = {
        "specimen": {"prim": "AudioRoller", "prim_path": "{ENV_REGEX_NS}/AudioRoller"},
        "support": {"prim": "AudioSupport", "prim_path": "{ENV_REGEX_NS}/AudioSupport"},
    }
    entries = {
        "*/AudioRoller/AudioSpecimen/*": {"kd": 1000.0, "mu": 0.6, "priority": 3},
        "*/AudioSupport/*": {"mu": 0.35, "priority": 2},
    }
    params = eg.contact_parameters(entries, ("specimen", "support"), bodies)
    assert params["contact_mu"] == pytest.approx(0.35)
    assert params["contact_kd"] == pytest.approx(1000.0)
    bad_entries = {"*/OtherParent/AudioRoller/AudioSpecimen/*": {"kd": 9999.0}}
    assert "contact_kd" not in eg.contact_parameters(bad_entries, ("specimen", "support"), bodies)


def test_a_fracture_trajectory_does_not_double_count_strain_work(tmp_path):
    t_c = np.arange(60, dtype=np.float64) / 30.0
    pw_c = np.where((t_c >= 0.5) & (t_c <= 1.2), 0.05, 0.0)
    drv_c = tmp_path / "porcelain_driver.npz"
    src_dir = tmp_path / "sources"
    src_dir.mkdir(exist_ok=True)
    traj_c = src_dir / "porcelain_traj.json"
    traj_bytes = json.dumps({
        "samples": [
            {"time_s": float(ti), "state": {"fracture": 0.0 if ti < 0.9 else (0.6 if ti < 1.2 else 1.0), "no_contact": False}}
            for ti in t_c
        ]
    }).encode("utf-8")
    traj_c.write_bytes(traj_bytes)
    sha_c = hashlib.sha256(traj_bytes).hexdigest()
    np.savez(drv_c, times=t_c, power_w=pw_c, event_energy_j=np.zeros(60), physical_source_sha256=np.array(sha_c))
    obs_c = extract_scene_observation(
        {
            "driver": str(drv_c),
            "scene_channels": [["impact", ["ceramic", "press"]]],
        },
        _resources(tmp_path), 2.0,
    )
    assert obs_c.soft_submode == "porcelain_crush"
    assert len(obs_c.events) == 2
    assert sum(e.energy_j for e in obs_c.events) > 0.02
    assert float(np.max(np.abs(obs_c.power_w_48k))) == 0.0


def test_a_sparse_bed_shears_across_every_seed_and_stays_causal():
    n_s = int(0.5 * SR)
    pw_sparse = np.zeros(n_s, dtype=np.float64)
    pw_sparse[4800:12000] = 3.0e-4  # 4.5e-5 J in total, about 0.25 occupancy on 8 mm wood beads
    for s_i in range(10):
        obs_g = CausalSceneObservation(
            "granular_flow", 0.5, n_s, seed=100 + s_i, granular_submode="block_drop",
            primary_material="wood_medium", secondary_material="ceramic",
            grain_radius_m=0.008, grain_mass_kg=0.0015,
            support_dims_m=(0.18, 0.18, 0.003), vessel_floor_thickness_m=0.003,
            power_w_48k=pw_sparse,
        )
        bed, _, _ = dc.render_grains(obs_g, SR, 0.186)
        assert float(np.sum(bed ** 2)) > 0.0
        assert float(np.max(np.abs(bed[:4800]))) == 0.0
    pw_sparse2 = pw_sparse.copy()
    pw_sparse2[12000:] = 0.05
    obs_g1 = CausalSceneObservation(
        "granular_flow", 0.5, n_s, seed=42, granular_submode="block_drop",
        primary_material="wood_medium", secondary_material="ceramic",
        grain_radius_m=0.008, grain_mass_kg=0.0015,
        support_dims_m=(0.18, 0.18, 0.003), vessel_floor_thickness_m=0.003,
        power_w_48k=pw_sparse,
    )
    bed1, _, _ = dc.render_grains(obs_g1, SR, 0.186)
    bed2, _, _ = dc.render_grains(replace(obs_g1, power_w_48k=pw_sparse2), SR, 0.186)
    np.testing.assert_array_equal(bed1[:12000], bed2[:12000])
