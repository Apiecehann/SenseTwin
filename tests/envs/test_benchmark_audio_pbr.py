"""Bench training and preview must use the same native PBR evidence."""

import io
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.collector_audio import (
    ContactImpact,
    ContactWork,
    render_contacts,
    render_driver,
    synthesize_fast_audio_mel,
    waveform_to_causal_logmel,
)
from sensetwin.envs.sim2real_bench.collector_record import impact_export

META = SimpleNamespace(material="ceramic_2", mass_kg=0.24)
POS = (0.4, 0.1, 0.1)
IMPACT = ContactImpact(0.1, 0.007, "pair", 0.12, 0, position_m=POS)
WORK = ContactWork(0.1, 0.01, "pair", POS, 0, 1e-5, 0, 0, 0.3, 0)


def _driver():
    buffer = io.BytesIO()
    np.savez(
        buffer, duration_s=[0.2], audio_seed=123,
        impulse_times=[0.1], impulse_energy_j=[0.007],
        friction_json=json.dumps([asdict(WORK)]),
        **impact_export([IMPACT]),
    )
    buffer.seek(0)
    return buffer


def test_training_matches_overlapping_preview():
    wave, strike, friction, meta = render_driver(_driver(), META)
    assert wave.shape == (9600,)
    assert wave.dtype == np.float32
    assert np.isfinite(wave).all()
    assert strike.any() and friction.any()
    np.testing.assert_allclose(wave, strike + friction, atol=1e-8)
    assert meta["events_count"] == 1
    assert meta["rendered_work_j"] == pytest.approx(1e-5)
    mel = synthesize_fast_audio_mel(
        META, [(0.1, 0.007, "contact")], 0.2, 6, 123,
        friction=[WORK], impacts=[IMPACT],
    )
    np.testing.assert_array_equal(mel, waveform_to_causal_logmel(wave, 6))
    np.testing.assert_array_equal(mel[0], -8.0)


def test_motion_without_dissipation_cannot_drive_sound():
    work = replace(WORK, rolling_work_j=0, slip_speed_m_s=1)
    wave, *_ = render_contacts(META, 0.2, 42, [], [work])
    np.testing.assert_array_equal(wave, 0)


def test_spin_alone_and_simultaneous_pair_work():
    spin = replace(
        WORK, pair_id="second", rolling_work_j=0, spin_work_j=1e-5,
        rolling_speed_rad_s=0, spin_speed_rad_s=0.3,
    )
    wave, strike, friction, _ = render_contacts(META, 0.2, 42, [], [spin])
    np.testing.assert_array_equal(wave, friction)
    assert friction.any()
    assert not strike.any()
    *_, meta = render_contacts(META, 0.2, 42, [], [spin, WORK])
    assert meta["rendered_work_j"] == pytest.approx(2e-5)


def test_missing_native_library_raises(monkeypatch):
    monkeypatch.setenv("SENSETWIN_PBR_SDT_LIBRARY", "missing-bench.dll")
    with pytest.raises(OSError):
        render_driver(_driver(), META)


def test_missing_work_schema_raises():
    driver = io.BytesIO()
    np.savez(driver, duration_s=[0.2])
    driver.seek(0)
    with pytest.raises(KeyError, match="friction_json"):
        render_driver(driver, META)


def test_mel_does_not_read_a_future_control_step():
    wave = np.zeros(4800, dtype=np.float32)
    wave[1600] = 1
    mel = waveform_to_causal_logmel(wave, 3)
    np.testing.assert_array_equal(mel[0], -8.0)
    assert mel[1].max() > -8.0


def test_authored_strike_and_contact_at_same_time():
    mel = synthesize_fast_audio_mel(
        META, [(0.1, 0.007, "authored"), (0.1, 0.007, "contact")],
        0.2, 6, 42, friction=[], impacts=[IMPACT],
    )
    single = synthesize_fast_audio_mel(
        META, [(0.1, 0.007, "contact")], 0.2, 6, 123,
        friction=[], impacts=[IMPACT],
    )
    assert not np.array_equal(mel, single)


def test_all_registered_materials_resolve():
    from sensetwin.envs.sim2real_bench.collector_audio_scene import _scene
    from sensetwin.envs.sim2real_bench.sim26_registry import sim26_all_tasks

    tasks = sim26_all_tasks()
    assert len(tasks) == 26
    for task in tasks.values():
        obs = _scene(task.audio_meta, 0.1, 42)
        assert obs.primary_material


def test_replay_seed_is_required_and_overridable():
    archive = io.BytesIO()
    np.savez(archive, friction_json="[]")
    archive.seek(0)
    with pytest.raises(KeyError, match="audio_seed"):
        render_driver(archive, META, seed=42)
    first, *_, original = render_driver(_driver(), META)
    other, *_, changed = render_driver(_driver(), META, seed=42)
    assert original["seed"] == 123
    assert changed["seed"] == 42
    assert not np.array_equal(first, other)


def test_single_step_mug_rolling_reaches_listener():
    meta = SimpleNamespace(material="ceramic_2", mass_kg=0.099)
    row = replace(WORK, pair_id="mug_rack", dt_s=1 / 960)
    wave, *_, details = render_contacts(meta, 0.2, 42, [], [row])
    assert wave[4850:].any()
    assert not wave[:4800].any()
    bodies = details["voices"][0]["geometry"]
    assert bodies["specimen"]["shape"] == "open_cyl_vessel"
    assert bodies["support"]["kinematic"]
    assert bodies["support"]["material"] == "hardwood"
    moved = replace(row, position_m=(0.8, 0.3, 0.2))
    shifted, *_ = render_contacts(meta, 0.2, 42, [], [moved])
    assert not np.array_equal(wave, shifted)


def test_independent_pair_and_mechanism_waveforms_add():
    row = replace(WORK, spin_work_j=1e-5, spin_speed_rad_s=0.3)
    slip = replace(
        WORK, pair_id="other", rolling_work_j=0, friction_work_j=1e-5,
        slip_speed_m_s=0.03,
    )
    spin = replace(row, rolling_work_j=0)
    wave, *_, details = render_contacts(META, 0.2, 42, [], [row, slip])
    isolated = [
        render_contacts(META, 0.2, 42, [], [item])[0]
        for item in (slip, WORK, spin)
    ]
    np.testing.assert_array_equal(wave, sum(isolated))
    assert len(details["voices"]) == 3
    assert details["rendered_work_j"] == pytest.approx(3e-5)
    assert not np.array_equal(isolated[1], isolated[2])
