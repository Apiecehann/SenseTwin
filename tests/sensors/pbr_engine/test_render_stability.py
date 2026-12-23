"""Fluid rendering stability and native ordering."""

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine import distributed_contact as dc
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from physical_fixtures import ROOT, renderer as renderer


def test_droplets_are_sorted_before_native_call(renderer):
    # Droplets arrive out of order; the native call must see them sorted.
    n = 4800
    captured = {}

    class _FluidStub:
        def run(self, jobs):
            (job,) = jobs
            data = job.data.fluid
            k = int(data.n_drops)
            captured["times"] = [float(data.drop_times_s[i]) for i in range(k)]
            captured["radii"] = [float(data.drop_radii_m[i]) for i in range(k)]
            captured["amps"] = [float(data.drop_amps[i]) for i in range(k)]
            out_arr = np.ctypeslib.as_array(
                data.out_audio, shape=(int(data.n_samples),)
            )
            for t_d, a_d in zip(captured["times"], captured["amps"]):
                idx = int(round(t_d * job.sample_rate))
                if 0 <= idx < len(out_arr):
                    out_arr[idx] += a_d
            return [0]

    fluid_renderer = object.__new__(PBRPhysicalRenderer)
    fluid_renderer.lib = renderer.lib
    fluid_renderer.native_batch = _FluidStub()
    obs_fl = CausalSceneObservation(
        "fluid_basin_stir",
        0.1,
        n,
        9,
        fluid_submode="object_drop",
        primary_material="water",
        secondary_material="ceramic",
        droplet_events=[(0.075, 0.003, 0.2), (0.010, 0.002, 0.1)],
    )
    y_fl, _ = fluid_renderer.render_stream_window(obs_fl)
    assert captured["times"] == pytest.approx([0.010, 0.075])
    assert captured["radii"] == pytest.approx([0.002, 0.003])
    assert captured["amps"] == pytest.approx([0.1, 0.2])
    first_nz = int(np.flatnonzero(np.abs(y_fl) > 1.0e-6)[0])
    # 600 samples is 12.5 ms; the sorted train starts with the 10 ms drop.
    assert first_nz < 600


def test_fluid_buffer_length_mismatch_is_rejected():
    n = 4800
    fluid_renderer = object.__new__(PBRPhysicalRenderer)
    with pytest.raises(ValueError):
        fluid_renderer._call_fluid_c(
            np.zeros(n),
            np.zeros(100),
            np.zeros(0),
            np.zeros(0),
            np.zeros(0),
            0.001,
            0.004,
            1.8,
            0.14,
            1.05,
            1.0,
            1.0,
            0.12,
            0.04,
            3.2,
            0.0,
            [],
            1,
            n_samples=n,
        )


def test_native_fluid_starts_sorted_train_early(renderer):
    n = 4800
    obs_fl = CausalSceneObservation(
        "fluid_basin_stir",
        0.1,
        n,
        9,
        fluid_submode="object_drop",
        primary_material="water",
        secondary_material="ceramic",
        droplet_events=[(0.075, 0.003, 0.2), (0.010, 0.002, 0.1)],
    )
    candidates = (
        ROOT / "build" / "libsdt_pbr_fluid.so",
        ROOT / ".pytest_cache" / "native66" / "pbr.dll",
    )
    library = next((path for path in candidates if path.is_file()), None)
    if library is None:
        pytest.skip("native SDT fluid library not available")
    real_r = PBRPhysicalRenderer(renderer.lib, library)
    y_real, _ = real_r.render_stream_window(obs_fl)
    nz_real = int(np.flatnonzero(np.abs(y_real) > 1.0e-6)[0])
    # 600 samples is 12.5 ms; the sorted train starts with the 10 ms drop.
    assert nz_real < 600


def test_viscous_lift_mixes_discrete_water_slaps(renderer):
    n = 4800
    obs_vl = CausalSceneObservation(
        "fluid_basin_stir",
        0.1,
        n,
        9,
        fluid_submode="viscous_lift",
        primary_material="water",
        secondary_material="ceramic",
        events=[DiscreteStrikeEvent(0.02, 0.005, event_role="water_slap")],
    )
    y_vl, _ = renderer.render_stream_window(obs_vl)
    assert float(np.max(np.abs(y_vl))) > 1.0e-4


def test_single_sample_power_spike_stays_passive():
    n = 4800
    pw_spike = np.zeros(n)
    pw_spike[100] = 10.0
    obs_spike = CausalSceneObservation(
        "fluid_basin_stir",
        0.1,
        n,
        1,
        fluid_submode="viscous_lift",
        primary_material="water",
        mass_kg=0.1,
        specimen_dims_m=(0.10, 0.10, 0.001),
        power_w_48k=pw_spike,
    )
    p_film, _ = dc.film_drain(obs_spike, SR)
    e_film = 4.0 * math.pi * float(np.sum(p_film**2)) / (AIR_IMPEDANCE * SR)
    # Radiation stays within 5% of the single-sample 10 W film work.
    assert e_film <= (10.0 / SR) * 1.05


def test_liquid_entry_impulse_stays_finite():
    imp = np.zeros(480)
    imp[0] = 1.0
    y_le = dc.liquid_entry(imp, 1.0e-5, 1000.0, 3162.0, SR)
    assert np.all(np.isfinite(y_le))
