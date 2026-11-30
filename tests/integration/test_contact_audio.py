"""Real solver contacts and optional pinned Clatter integration."""
import os
import shutil
from pathlib import Path
import numpy as np
import pytest
from hardware.sensors.acoustics import ClatterImpact, synthesize
from tools.contact_audio import capture

pytestmark = pytest.mark.slow


def test_actual_contact_time_and_no_contact():
    events, _, trace, mass = capture(render=False, duration_s=1.)
    assert mass == pytest.approx(1.)
    assert events and .20 < events[0].time_s < .40
    assert events[0].speed_m_s > 1.
    assert np.linalg.norm(events[0].force_world_n) > 1.
    assert np.isfinite(trace).all()
    empty, _, _, _ = capture(render=False, duration_s=.1, drop_height_m=10.)
    assert empty == []


def test_pinned_clatter_replays_and_responds_to_speed_and_material():
    folder = Path(os.environ.get("OSL_CLATTER_DIR", "assets/tools/clatter"))
    host = Path(os.environ.get("OSL_DOTNET", shutil.which("dotnet") or "assets/tools/dotnet/dotnet"))
    if not host.is_file() or not (folder / "Clatter.Core.dll").is_file():
        pytest.skip("optional pinned Clatter CLI are not installed")
    from dataclasses import replace
    events, _, _, mass = capture(render=False, duration_s=1.)
    generator = ClatterImpact(host, folder/"Clatter.Core.dll", mass_kg=mass)
    wave, placement = synthesize(events, generator, duration_s=3., seed=7)
    repeat, _ = synthesize(events, generator, duration_s=3., seed=7)
    np.testing.assert_array_equal(wave, repeat)
    assert np.count_nonzero(wave) > 100 and np.max(np.abs(wave.astype(float))) < 32767
    faster = generator(replace(events[0], speed_m_s=events[0].speed_m_s*1.5), 7)
    original = generator(events[0], 7)
    assert not np.array_equal(faster, original)
    assert np.sum(faster**2) / np.sum(original**2) == pytest.approx(1.5**2, rel=1e-4)
    wood = ClatterImpact(host, folder/"Clatter.Core.dll", primary="wood_hard_1", mass_kg=mass)
    assert not np.array_equal(wood(events[0], 7), original)
    assert all(abs(item["placement_error_s"]) <= .5/44100 + 1e-12 for item in placement)
