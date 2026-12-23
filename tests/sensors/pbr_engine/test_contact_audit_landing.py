import math
from dataclasses import replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from metadata_fixtures import observation
from physical_fixtures import renderer as renderer


def _landing_scene():
    """A block sliding on mineral stone onto a steel catchplate."""
    n = 4800
    hit = DiscreteStrikeEvent(
        0.060, 0.001, 0.4, event_role="catchplate_landing"
    )
    obs = replace(
        observation("wood"),
        n_samples=n,
        duration_s=n / SR,
        events=[hit],
        primary_shape="solid_block",
        primary_dims_m=(0.05, 0.05, 0.04),
        secondary_shape="flat_plate",
        secondary_is_static=True,
        secondary_material="steel",
        secondary_dims_m=(0.4, 0.4, 0.008),
        separate_slide_surface=True,
        slide_surface_material="mineral_stone",
        slide_dims_m=(0.28, 0.19, 0.10),
        slip_speed_48k=np.full(n, 0.2),
        power_w_48k=np.full(n, 0.01),
    )
    return obs, hit


def test_slide_surface_transfer_happens_at_landing(renderer, monkeypatch):
    obs, hit = _landing_scene()
    calls = []
    original = renderer._principled_slide

    def record(obs, plan, speed, power, *args, **kwargs):
        calls.append((plan.strip, power.copy()))
        return original(obs, plan, speed, power, *args, **kwargs)

    monkeypatch.setattr(renderer, "_principled_slide", record)
    renderer.render_stream_window(obs)[0]
    (upper, launch), (lower, landed) = calls
    assert (upper, lower) == (
        material("mineral_stone").scrape_strip,
        material("steel").scrape_strip,
    )
    split = math.ceil(hit.time_s * SR)
    assert np.all(launch[:split] > 0) and not np.any(launch[split:])
    np.testing.assert_equal(launch + landed, obs.power_w_48k)


def test_catchplate_landing_trace_is_prefix_exact(renderer):
    obs, hit = _landing_scene()
    signal = renderer.render_stream_window(obs)[0]
    split = math.ceil(hit.time_s * SR)
    prefix = replace(
        obs,
        events=[],
        duration_s=hit.time_s,
        n_samples=split,
        slip_speed_48k=obs.slip_speed_48k[:split],
        power_w_48k=obs.power_w_48k[:split],
    )
    np.testing.assert_array_equal(
        renderer.render_stream_window(prefix)[0], signal[:split]
    )
