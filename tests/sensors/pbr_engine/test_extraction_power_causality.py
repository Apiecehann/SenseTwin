"""Causality checks ensuring later events cannot rewrite earlier power."""
import hashlib
import json

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR


def test_late_impact_leaves_earlier_power_unchanged(tmp_path):
    # Flat paddle adding 0.8s impact never changes pw_48k at 0.1s
    t10 = np.linspace(0.0, 1.0, 31)
    cfg_pad = tmp_path / "pad_c.json"
    cfg_pad.write_text(
        json.dumps(
            {
                "scene": {
                    "specimen": {"spawn": {"size": [0.06, 0.06, 0.012]}},
                    "support": {"spawn": {"size": [0.2, 0.2, 0.08]}},
                }
            }
        ),
        encoding="utf-8",
    )
    d_p0, d_p1 = tmp_path / "pad0.npz", tmp_path / "pad1.npz"
    ee0 = np.zeros_like(t10)
    ee1 = np.zeros_like(t10)
    ee1[24] = 0.01  # 0.8s
    np.savez(
        d_p0,
        times=t10,
        power_w=np.full_like(t10, 0.08),
        event_energy_j=ee0,
    )
    np.savez(
        d_p1,
        times=t10,
        power_w=np.full_like(t10, 0.08),
        event_energy_j=ee1,
    )
    o_p0 = extract_scene_observation(
        {
            "driver": str(d_p0),
            "scene_channels": [
                ["fluid", ["liquid", "receiver"]],
                ["impact", ["liquid", "receiver"]],
            ],
            "evidence_files": {"config_json": str(cfg_pad)},
        },
        {"canonical": str(tmp_path), "contacts": str(tmp_path)},
        1.0,
    )
    o_p1 = extract_scene_observation(
        {
            "driver": str(d_p1),
            "scene_channels": [
                ["fluid", ["liquid", "receiver"]],
                ["impact", ["liquid", "receiver"]],
            ],
            "evidence_files": {"config_json": str(cfg_pad)},
        },
        {"canonical": str(tmp_path), "contacts": str(tmp_path)},
        1.0,
    )
    assert (
        o_p0.fluid_submode == "surface_slap"
        and o_p1.fluid_submode == "surface_slap"
    )
    assert o_p0.power_w_48k[int(0.1 * SR)] == pytest.approx(
        o_p1.power_w_48k[int(0.1 * SR)]
    )


def test_hinge_restart_bleeds_no_power(tmp_path):
    # Hinge stationary 1W power before restart at 1.1e-4 never bleeds MN
    # spike onto first moving sample
    t_h = np.arange(30, dtype=np.float64) / 30.0
    pw_h = np.where(t_h < 0.2, 1.0, 1.0e-5)
    sv_h = np.where(t_h < 0.2, 0.0, 1.1e-4)
    dh, jh = tmp_path / "dh.npz", tmp_path / "jh.npz"
    np.savez(dh, times=t_h, power_w=pw_h, event_energy_j=np.zeros_like(t_h))
    np.savez(jh, signed_velocity=sv_h, metadata=json.dumps({"fps": 30.0}))
    oh = extract_scene_observation(
        {
            "driver": str(dh),
            "joint_npz_path": str(jh),
            "scene_channels": [["joint", ["hinge", "door"]]],
        },
        {"canonical": str(tmp_path), "contacts": str(tmp_path)},
        1.0,
    )
    assert float(np.max(oh.power_w_48k)) < 1.0e-4
    assert float(np.max(oh.load_n_48k)) < 50.0


def test_no_contact_power_emits_no_fracture_events(tmp_path):
    # Porcelain: no_contact=True power never feeds crack, zero work emits
    # zero events
    t10 = np.linspace(0.0, 1.0, 31)
    src_d = tmp_path / "sources"
    src_d.mkdir(exist_ok=True)
    tr_nc = json.dumps(
        {
            "samples": [
                {
                    "time_s": float(ti),
                    "state": {
                        "fracture": 0.0 if ti < 0.6 else 1.0,
                        "no_contact": bool(ti < 0.5),
                    },
                }
                for ti in t10
            ]
        }
    ).encode()
    (src_d / "nc.json").write_bytes(tr_nc)
    d_nc = tmp_path / "d_nc.npz"
    np.savez(
        d_nc,
        times=t10,
        power_w=np.where(t10 < 0.5, 1.0, 0.0),
        event_energy_j=np.zeros_like(t10),
        physical_source_sha256=np.array(hashlib.sha256(tr_nc).hexdigest()),
    )
    o_nc = extract_scene_observation(
        {
            "driver": str(d_nc),
            "scene_channels": [["impact", ["ceramic", "press"]]],
        },
        {"canonical": str(tmp_path), "contacts": str(tmp_path)},
        1.0,
    )
    assert len(o_nc.events) == 0


def test_empty_events_json_matches_absent(tmp_path):
    # Empty events_json="{}" matches absent events_json for elastic_rubber
    # + woven_textile_mat
    t10 = np.linspace(0.0, 1.0, 31)
    ee1 = np.zeros_like(t10)
    ee1[24] = 0.01  # 0.8s
    d_eb0, d_eb1 = tmp_path / "eb0.npz", tmp_path / "eb1.npz"
    np.savez(
        d_eb0,
        times=t10,
        power_w=np.zeros_like(t10),
        event_energy_j=ee1,
    )
    np.savez(
        d_eb1,
        times=t10,
        power_w=np.zeros_like(t10),
        event_energy_j=ee1,
        events_json=np.array("{}"),
    )
    o_eb0 = extract_scene_observation(
        {
            "driver": str(d_eb0),
            "scene_channels": [
                ["impact", ["elastic_rubber", "woven_textile_mat"]]
            ],
        },
        {"canonical": str(tmp_path), "contacts": str(tmp_path)},
        1.0,
    )
    o_eb1 = extract_scene_observation(
        {
            "driver": str(d_eb1),
            "scene_channels": [
                ["impact", ["elastic_rubber", "woven_textile_mat"]]
            ],
        },
        {"canonical": str(tmp_path), "contacts": str(tmp_path)},
        1.0,
    )
    assert (
        o_eb0.mechanism_kind == "elastic_bounce"
        and o_eb1.mechanism_kind == "elastic_bounce"
    )
