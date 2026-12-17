"""Material-specific routing and event generation for extraction."""
import json

import numpy as np

from extraction_fixtures import _roots, _write_npz, _write_source_json
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)


def test_rope_break_is_not_wood_fan_snap(tmp_path):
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


def test_rope_break_emits_event(tmp_path):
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


def test_paper_sheet_is_not_non_contact(tmp_path):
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


def test_paper_fold_emits(tmp_path):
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


def test_drop_droplets_follow_impact(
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


def test_stir_shutdown_emits_no_withdrawal_drips(tmp_path):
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


def test_dry_granular_contact_emits_no_droplets(tmp_path):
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


def test_scoop_submode_ignores_clip_duration(tmp_path):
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


def test_scoop_metered_power_ignores_clip_duration(tmp_path):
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
