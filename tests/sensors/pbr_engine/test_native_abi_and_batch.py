"""Native ABI guards, preset strips and batch manifest integrity."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
ENGINE_DIR = ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from scripts import render_sonic_bench_pbr as batch
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.presets import PBRAcousticLibrary
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from test_physical_plan_gates import renderer


def test_the_quad_export_takes_the_ctypes_parameters_in_order():
    exports = (ENGINE_DIR / "native" / "principled_exports.cpp").read_text(
        encoding="utf-8")
    m = re.search(
        r'PBR_ABI int sdt_pbr_render_principled_impacts_quad\((.*?)\)',
        exports, re.S)
    assert m is not None
    params = [p.split()[-1].lstrip("*") for p in m[1].split(",")]
    assert params == [
        "modes_a", "n_modes_a", "quad_a", "ev_pickup_a",
        "modes_b", "n_modes_b", "quad_b", "ev_pickup_b",
        "events", "n_events", "seating_decay", "sample_rate",
        "out_audio", "out_force", "out_dforce_dt",
        "event_force", "event_dforce_dt", "pulse_stride", "n_samples",
    ]


def test_every_sdt_entry_point_takes_the_session_that_owns_the_global_lock():
    native = "\n".join(path.read_text(encoding="utf-8") for path in
                       sorted((ENGINE_DIR / "native").glob("*.cpp")))
    # One process-global sample rate, so every SDT-backed entry point takes the
    # session that owns the lock and sets that rate.
    assert "std::mutex g_sdt_mutex" in native
    for source in ("sdt_fluid.cpp", "sdt_friction.cpp"):
        text = (ENGINE_DIR / "native" / source).read_text(encoding="utf-8")
        assert "SdtSession session(" in text, source


def test_the_fluid_configure_lambda_sets_the_max_radius_before_the_min_radius():
    native = "\n".join(path.read_text(encoding="utf-8") for path in
                       sorted((ENGINE_DIR / "native").glob("*.cpp")))
    # MaxRadius must be configured strictly before MinRadius in the fluid
    # configure lambda.
    pos_max = native.index("SDTFluidFlow_setMaxRadius(flow, hi)")
    pos_min = native.index("SDTFluidFlow_setMinRadius(flow, lo)")
    assert pos_max < pos_min


def test_the_unloaded_friction_separation_clears_the_bristle_displacement():
    friction = (ENGINE_DIR / "native" / "sdt_friction.cpp").read_text(
        encoding="utf-8")
    sep_block = friction[friction.index("void FrictionVoice::separate()"):
                         friction.index("void FrictionVoice::load(")]
    assert "if (normal <= kSeparationFloor)" in friction
    assert "SDTInteractor_computeForce(contact_.get())" in sep_block


def test_every_extern_c_entry_point_catches_cpp_exceptions():
    native = "\n".join(path.read_text(encoding="utf-8") for path in
                       sorted((ENGINE_DIR / "native").glob("*.cpp")))
    entry_points = re.findall(r"PBR_ABI int (sdt_pbr_render_\w+)\(", native)
    assert len(entry_points) == 4
    assert native.count("catch (...)") >= len(entry_points)


def test_the_native_render_rejects_a_mismatched_seating_decay(renderer):
    wood = resolve_si_material("hardwood")
    g = BodyGeometrySpec("hardwood", "solid_block", 0.1, (0.05, 0.05, 0.05))
    plan = compile_two_body_impact_plan(wood, wood, g, g, [ImpactEvent(0.01, 0.5, (0.0, 0.0, 0.0), 0.01)])
    with pytest.raises(ValueError, match="seating_decay"):
        renderer._principled_native(plan, 4800, np.ones(100))


def test_the_native_render_rejects_a_contact_count_that_outruns_the_modal_bank(renderer):
    from dataclasses import replace

    wood = resolve_si_material("hardwood")
    g = BodyGeometrySpec("hardwood", "solid_block", 0.1, (0.05, 0.05, 0.05))
    plan = compile_two_body_impact_plan(wood, wood, g, g, [ImpactEvent(0.01, 0.5, (0.0, 0.0, 0.0), 0.01)])
    # A valid 1-row ModalBank paired with 2 contacts must be caught at the
    # native boundary.
    if len(plan.body_a.frequency_hz) > 0:
        bad_plan = replace(plan, contacts=(plan.contacts[0], plan.contacts[0]))
        with pytest.raises(ValueError, match="ev_pickup_a"):
            renderer._principled_native(bad_plan, 4800, np.ones(4800))


def test_a_negative_drawer_stroke_matches_the_positive_stroke_audio(renderer):
    n = 4800
    obs_pos = CausalSceneObservation(
        "joint_lugre_and_seal", 0.1, n, 11, joint_submode="wood_drawer",
        primary_material="hardwood", secondary_material="hardwood",
        specimen_dims_m=(0.3, 0.25, 0.1), mass_kg=1.0, contact_mu=0.35,
        load_n_48k=np.full(n, 20.0), slip_speed_48k=np.full(n, 0.12),
    )
    obs_neg = CausalSceneObservation(
        "joint_lugre_and_seal", 0.1, n, 11, joint_submode="wood_drawer",
        primary_material="hardwood", secondary_material="hardwood",
        specimen_dims_m=(0.3, 0.25, 0.1), mass_kg=1.0, contact_mu=0.35,
        load_n_48k=np.full(n, 20.0), slip_speed_48k=np.full(n, -0.12),
    )
    y_pos, _ = renderer.render_mono_48k(obs_pos)
    y_neg, _ = renderer.render_mono_48k(obs_neg)
    assert float(np.sqrt(np.mean(y_neg ** 2))) > 1.0e-4
    assert float(np.sqrt(np.mean(y_neg ** 2))) == pytest.approx(float(np.sqrt(np.mean(y_pos ** 2))), rel=0.05)


def test_a_missing_strip_directory_raises_file_not_found(tmp_path):
    lib_missing = PBRAcousticLibrary(scrape_materials_dir=tmp_path / "does_not_exist")
    with pytest.raises(FileNotFoundError, match="does_not_exist"):
        lib_missing.load_scrape_strip("ceramic")


def test_an_empty_strip_directory_raises_file_not_found(tmp_path):
    empty_dir = tmp_path / "empty_strips"
    empty_dir.mkdir()
    lib_empty = PBRAcousticLibrary(scrape_materials_dir=empty_dir)
    with pytest.raises(FileNotFoundError, match="ceramic"):
        lib_empty.load_scrape_strip("ceramic")


def test_a_malformed_scrape_strip_is_rejected(tmp_path):
    strips = tmp_path / "strips"
    strips.mkdir()
    (strips / "bad_len.bytes").write_bytes(b"\x00" * 12)
    (strips / "bad_nan.bytes").write_bytes(np.array([1.0, float("nan"), 0.1], dtype="<f8").tobytes())

    lib = PBRAcousticLibrary(scrape_materials_dir=strips)
    with pytest.raises(ValueError, match="Malformed scrape strip"):
        lib.load_scrape_strip("bad_len")
    with pytest.raises(ValueError, match="Malformed scrape strip"):
        lib.load_scrape_strip("bad_nan")


def test_a_short_scrape_strip_yields_a_finite_grain_envelope(tmp_path):
    strips = tmp_path / "strips"
    strips.mkdir()
    short_vals = np.concatenate([[1.5], np.sin(np.linspace(0.0, 20.0, 95)) * 1.0e-5]).astype("<f8")
    (strips / "poplar_wood.bytes").write_bytes(short_vals.tobytes())

    lib = PBRAcousticLibrary(scrape_materials_dir=strips)
    env = lib.eval_scrape_grain_envelope("poplar_wood", np.linspace(0.0, 0.2, 480), seed=3, depth=0.2)
    assert env.shape == (480,) and np.all(np.isfinite(env))


def test_a_fallback_strip_is_not_cached_under_the_requested_name(tmp_path):
    strips = tmp_path / "strips"
    strips.mkdir()
    short_vals = np.concatenate([[1.5], np.sin(np.linspace(0.0, 20.0, 95)) * 1.0e-5]).astype("<f8")
    (strips / "poplar_wood.bytes").write_bytes(short_vals.tobytes())

    lib = PBRAcousticLibrary(scrape_materials_dir=strips)
    h_fallback, _, r_fallback = lib.load_scrape_strip("ceramic")
    assert r_fallback == pytest.approx(1.5)
    assert "ceramic" not in lib._strip_cache
    ceramic_vals = np.concatenate([[3.25], np.cos(np.linspace(0.0, 30.0, 512)) * 2.0e-5]).astype("<f8")
    (strips / "ceramic.bytes").write_bytes(ceramic_vals.tobytes())
    h_real, _, r_real = lib.load_scrape_strip("ceramic")
    assert r_real == pytest.approx(3.25) and len(h_real) == 512


def test_the_release_manifest_check_rejects_empty_or_duplicate_inventories():
    with pytest.raises(ValueError, match="364"):
        batch.validate_release_manifest([])
    valid_slots = [
        {"slot_key": f"P1_{i:02d}_{v}", "id": f"P1/{i:02d}_scene", "variant": v}
        for i in range(1, 92)
        for v in ("A", "B", "C", "D")
    ]
    batch.validate_release_manifest(valid_slots)
    dup_slots = list(valid_slots[:-1]) + [valid_slots[0]]
    with pytest.raises(ValueError, match="Duplicate"):
        batch.validate_release_manifest(dup_slots)


def test_the_zero_cheating_gate_rejects_task_ids_and_reversed_variants(tmp_path):
    batch.verify_zero_cheating_invariants(ENGINE_DIR)
    fake_eng = tmp_path / "fake_eng"
    fake_eng.mkdir()
    (fake_eng / "bad_id.py").write_text('x = "P1/01_tap"\n', encoding="utf-8")
    with pytest.raises(AssertionError, match="task-ID"):
        batch.verify_zero_cheating_invariants(fake_eng)
    (fake_eng / "bad_id.py").unlink()
    (fake_eng / "bad_var.py").write_text('def f(v):\n    return 1 if "A" == v else 2\n', encoding="utf-8")
    with pytest.raises(AssertionError, match="variant-letter"):
        batch.verify_zero_cheating_invariants(fake_eng)
    (fake_eng / "bad_var.py").write_text('# comment mentioning variant == "A"\nx = 1\n', encoding="utf-8")
    batch.verify_zero_cheating_invariants(fake_eng)


def test_wav_stats_accounts_for_every_sample_and_spectral_bin():
    st1 = batch.wav_stats(np.array([0.5]), sr=SR)
    assert st1["peak"] == pytest.approx(0.5) and st1["rms_dbfs"] > -10.0
    sig_tail = np.full(1201, 0.001)
    sig_tail[-1] = 1.0
    st_tail = batch.wav_stats(sig_tail, sr=SR)
    # Sample-weighted active RMS over 1201 samples is -30.79 dBFS (NOT -60 dBFS dropping tail, NOT -3.01 unweighted!).
    assert st_tail["active_rms_dbfs"] == pytest.approx(-30.79, abs=0.05)
    t = np.arange(SR, dtype=np.float64) / SR
    st_cos = batch.wav_stats(1.0 + np.cos(2.0 * math.pi * 3000.0 * t), sr=SR)
    assert st_cos["hi2k_pct"] == pytest.approx(33.3, abs=0.2)  # Was 20.0% without one-sided 2x weights!
    assert st_cos["centroid_hz"] == pytest.approx(1000.0, abs=1.0)  # Was 600.0 Hz!


def test_pcm16_writing_rejects_unencodable_samples(tmp_path):
    with pytest.raises(ValueError, match="NaN|Inf"):
        batch.write_pcm16_atomic(np.array([0.1, float("nan")]), tmp_path / "nan.wav", SR)
    with pytest.raises(ValueError, match="headroom"):
        batch.write_pcm16_atomic(np.array([1.25, -1.25]), tmp_path / "clip.wav", SR)


def test_an_atomic_pcm16_write_keeps_the_linked_deliverable_unchanged(tmp_path):
    phys_p = tmp_path / "phys.wav"
    final_p = tmp_path / "final.wav"
    batch.write_pcm16_atomic(np.full(480, 0.25), phys_p, SR)
    batch.link_or_copy(phys_p, final_p)
    old_bytes = final_p.read_bytes()
    # Overwriting phys_p atomically must leave final_p on the old bytes until
    # the deliverable is relinked.
    batch.write_pcm16_atomic(np.full(480, 0.75), phys_p, SR)
    assert final_p.read_bytes() == old_bytes


def test_the_supplement_seed_depends_only_on_the_clip_key():
    assert batch.clip_supplement_seed("P6_06_stir_A") == batch.clip_supplement_seed("P6_06_stir_A")
    assert batch.clip_supplement_seed("P6_06_stir_A") != batch.clip_supplement_seed("P6_06_stir_B")


def test_the_html_report_escapes_injected_markup():
    report = {
        "engine_revision": batch.ENGINE_REVISION,
        "total_slots": 1,
        "slots": [{
            "slot_key": "P1_01_A", "id": "P1/01_tap", "family": "P1", "variant": "A",
            "version": "canonical", "title_zh": "Bad </script><img onerror=alert(1)>",
            "duration_s": 1.0, "variant_desc": "test", "mechanism": "rigid",
            "provenance_note": "ok", "verified_non_contact": False,
            "events_count": 1, "droplets_count": 0, "is_pilot26": False,
            "v53_phys_stats": {"active_rms_dbfs": -20.0, "peak": 0.2, "hi2k_pct": 10.0},
            "v53_supp_stats": None, "old_stats": {"rms_dbfs": -22.0},
            "rel_phys_mp4": "a.mp4", "old_mp4_rel": "b.mp4", "rel_supp_mp4": None,
        }],
    }
    html = batch.build_full_364_html(report)
    assert "</script><img" not in html
    assert "\\u003c/script\\u003e" in html
    assert ".innerHTML" not in html
    assert batch.ENGINE_REVISION in html


def test_the_html_report_rejects_a_non_finite_duration():
    report = {
        "engine_revision": batch.ENGINE_REVISION,
        "total_slots": 1,
        "slots": [{
            "slot_key": "P1_01_A", "id": "P1/01_tap", "family": "P1", "variant": "A",
            "version": "canonical", "title_zh": "Bad </script><img onerror=alert(1)>",
            "duration_s": 1.0, "variant_desc": "test", "mechanism": "rigid",
            "provenance_note": "ok", "verified_non_contact": False,
            "events_count": 1, "droplets_count": 0, "is_pilot26": False,
            "v53_phys_stats": {"active_rms_dbfs": -20.0, "peak": 0.2, "hi2k_pct": 10.0},
            "v53_supp_stats": None, "old_stats": {"rms_dbfs": -22.0},
            "rel_phys_mp4": "a.mp4", "old_mp4_rel": "b.mp4", "rel_supp_mp4": None,
        }],
    }
    report_nan = dict(report, slots=[dict(report["slots"][0], duration_s=float("nan"))])
    with pytest.raises(ValueError):
        batch.build_full_364_html(report_nan)
