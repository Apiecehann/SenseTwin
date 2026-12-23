"""Fluid supplement mixing and causal film drainage."""

from dataclasses import replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine import distributed_contact as dc
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.supplement import (
    WorldSonusFluidSupplement,
    select_fluid_supplement_prompt,
)


def test_blend_preserves_dry_samples():
    supp = WorldSonusFluidSupplement()
    n = 4800
    rng = np.random.default_rng(123)
    phys = np.full(n, 0.4, dtype=np.float32)
    neu = rng.standard_normal(n).astype(np.float32)
    sub_mask = np.zeros(n, dtype=bool)
    sub_mask[1000:3500] = True
    obs_inel = CausalSceneObservation(
        "elastic_bounce",
        0.1,
        n,
        1,
        power_w_48k=np.ones(n),
        submerged_mask_48k=sub_mask,
    )
    assert select_fluid_supplement_prompt(obs_inel) is None
    np.testing.assert_array_equal(supp.blend(phys, neu, obs_inel), phys)
    obs_aux = CausalSceneObservation(
        "fluid_basin_stir",
        0.1,
        n,
        1,
        fluid_submode="stir",
        power_w_48k=np.zeros(0),
        aux_power_w_48k=np.ones(n) * 0.05,
        submerged_mask_48k=sub_mask,
        events=[DiscreteStrikeEvent(0.05, 0.01, event_role="set_down")],
    )
    out = supp.blend(phys, neu, obs_aux)
    # Outside the submerged mask the dry signal stays bit-exact.
    np.testing.assert_array_equal(out[:1000], phys[:1000])
    np.testing.assert_array_equal(out[3500:], phys[3500:])
    # A set-down at 50 ms protects a dry window around sample 2400.
    np.testing.assert_array_equal(out[2300:2600], phys[2300:2600])
    phys64 = np.zeros(n, dtype=np.float64)
    phys64[2400:2500] = 0.5  # inside the set_down protected dry window
    obs_l4 = CausalSceneObservation(
        "fluid_basin_stir",
        0.1,
        n,
        1,
        fluid_submode="stir",
        power_w_48k=np.full(n, 0.05),
        submerged_mask_48k=np.ones(n, dtype=bool),
        events=[DiscreteStrikeEvent(2450 / SR, 0.01, event_role="set_down")],
    )
    out64 = supp.blend(
        phys64, np.random.default_rng(1).standard_normal(n), obs_l4
    )
    assert out64.dtype == np.float64
    np.testing.assert_array_equal(out64, phys64)


def test_water_slap_duck_attenuates_submerged_texture():
    supp = WorldSonusFluidSupplement()
    n_s = 256
    rng = np.random.default_rng(123)
    obs_noduck = CausalSceneObservation(
        "fluid_basin_stir",
        n_s / SR,
        n_s,
        1,
        fluid_submode="stir",
        power_w_48k=np.ones(n_s) * 0.05,
        submerged_mask_48k=np.ones(n_s, dtype=bool),
    )
    obs_duck = replace(
        obs_noduck,
        events=[DiscreteStrikeEvent(0.002, 0.01, event_role="water_slap")],
    )
    p_s = np.full(n_s, 0.2, dtype=np.float32)
    n_s_raw = rng.standard_normal(n_s).astype(np.float32)
    o_no = supp.blend(p_s, n_s_raw, obs_noduck)
    o_dk = supp.blend(p_s, n_s_raw, obs_duck)
    assert float(np.max(np.abs(o_no - o_dk))) > 1.0e-4


def test_late_withdrawal_preserves_earlier_film_drain():
    pw1 = np.zeros(1000)
    pw1[:30] = 0.22
    pw2 = pw1.copy()
    pw2[500:] = 0.044
    o_f1 = CausalSceneObservation(
        "fluid_basin_stir",
        1000 / SR,
        1000,
        1,
        fluid_submode="viscous_lift",
        primary_material="water",
        mass_kg=0.01,
        specimen_dims_m=(0.30, 0.30, 0.002),
        power_w_48k=pw1,
    )
    o_f2 = replace(o_f1, power_w_48k=pw2)
    f1, _ = dc.film_drain(o_f1, SR)
    f2, _ = dc.film_drain(o_f2, SR)
    np.testing.assert_array_equal(f1[:450], f2[:450])
