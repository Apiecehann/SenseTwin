"""Physical response to independent acoustic controls."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine import (
    BodyGeometrySpec,
    SIMaterialPrior,
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine import distributed_contact as dc
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.contact import (
    hertz_duration,
    reduced_modulus,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    aperture_radiation,
    compile_two_body_slide_plan,
)

SR = 48000


def test_knobs_move_their_outputs_monotonically():
    base = resolve_si_material("hardwood")
    dims = (0.20, 0.14, 0.020)

    def spec_for(m):
        return BodyGeometrySpec(
            m.name,
            "flat_plate",
            m.density_kg_m3 * math.prod(dims),
            dims,
            dims[2],
        )

    f0_vals = []
    for r in (0.25, 0.45, 0.65, 0.85):
        m = base.with_knobs(rigidity=r)
        bank = compile_body_resonator(m, spec_for(m))
        f0_vals.append(float(bank.frequency_hz[0]))
    assert f0_vals == sorted(f0_vals) and f0_vals[-1] > 4.0 * f0_vals[0]

    mass_vals, freq_at_rho = [], []
    for d in (0.20, 0.45, 0.70, 0.90):
        m = base.with_knobs(density=d)
        bank = compile_body_resonator(m, spec_for(m))
        mass_vals.append(float(bank.mass_kg[0]))
        freq_at_rho.append(float(bank.frequency_hz[0]))
    assert (
        mass_vals == sorted(mass_vals)
        and mass_vals[-1] > 10.0 * mass_vals[0]
    )
    assert np.allclose(freq_at_rho, freq_at_rho[0], rtol=1e-6)

    _check_decay_and_contact(base, spec_for)
    _check_shell_and_grain(base)


def _check_decay_and_contact(base, spec_for):
    rt_vals = []
    for eta_k in (0.15, 0.35, 0.55, 0.75):
        m = base.with_knobs(internal_damping=eta_k)
        bank = compile_body_resonator(m, spec_for(m))
        rt_vals.append(float(bank.rt60_s[0]))
    assert (
        rt_vals == sorted(rt_vals, reverse=True)
        and rt_vals[0] > 10.0 * rt_vals[-1]
    )

    tau_vals = []
    steel = resolve_si_material("steel")
    for ch in (0.15, 0.40, 0.65, 0.90):
        m = base.with_knobs(contact_hardness=ch)
        tau_vals.append(
            hertz_duration(0.2, 0.02, reduced_modulus(m, steel), 1.0)
        )
    assert (
        tau_vals == sorted(tau_vals, reverse=True)
        and tau_vals[0] > 5.0 * tau_vals[-1]
    )


def _check_shell_and_grain(base):
    h_vals, f_shell = [], []
    for hol in (0.15, 0.35, 0.55, 0.75):
        ar = SIMaterialPrior.aspect_ratio_for_hollowness(hol)
        h_vals.append(ar)
        h_m = max(0.0004, 0.20 * ar)
        d_s = (0.20, 0.14, h_m)
        sp = BodyGeometrySpec(
            base.name,
            "flat_plate",
            base.density_kg_m3 * math.prod(d_s),
            d_s,
            h_m,
        )
        f_shell.append(
            float(compile_body_resonator(base, sp).frequency_hz[0])
        )
    assert h_vals == sorted(h_vals, reverse=True)
    assert f_shell == sorted(f_shell, reverse=True)

    gc_vals = []
    for gc in (0.20, 0.45, 0.70, 0.90):
        gm = resolve_si_material("seed_grain").with_knobs(
            granular_coarseness=gc
        )
        _, cut, _, _ = dc.grain_response(
            gm, base, 0.18, 0.004, SR, 0.4, 1.0
        )
        gc_vals.append(cut)
    assert gc_vals == sorted(gc_vals, reverse=True)


def test_porous_impact_plan_has_finite_volume_radiators():
    steel = resolve_si_material("steel")
    foam = resolve_si_material("open_cell_foam")

    custom_steel = steel.with_knobs(density=0.5)
    foam_max = foam.with_knobs(porosity_fibrous=1.0)
    a_spec = BodyGeometrySpec(
        custom_steel, "solid_sphere", 0.1, (0.02, 0.02, 0.02)
    )
    b_spec = BodyGeometrySpec(
        foam_max,
        "porous_mat",
        0.2,
        (0.20, 0.20, 0.02),
        support_boundary="table_resting",
        is_static=True,
    )

    plan_p = compile_two_body_impact_plan(
        custom_steel,
        foam_max,
        a_spec,
        b_spec,
        [ImpactEvent(0.01, 1.0, (0, 0, 0), 0.05)],
        resolved_geometry=True,
    )
    assert len(plan_p.contacts) == 1 and all(
        math.isfinite(vr.pressure_per_n)
        for vr in plan_p.contacts[0].volume_radiators
    )


def test_panel_radiation_follows_loss_exponent():
    hardwood = resolve_si_material("hardwood")
    flat = replace(hardwood, eta_freq_exp=0.0)
    mass = hardwood.density_kg_m3 * 0.2 * 0.2 * 0.01

    def efficiency(material):
        bank = compile_body_resonator(
            material,
            BodyGeometrySpec(
                material.name,
                "flat_table",
                mass,
                (0.2, 0.2, 0.01),
                0.01,
                "free",
            ),
        )
        return aperture_radiation(bank, 4000.0)

    assert efficiency(hardwood) < efficiency(flat) < 0.30


def _tiny_plan():
    steel = resolve_si_material("steel")

    custom_steel = steel.with_knobs(density=0.5)
    a_spec = BodyGeometrySpec(
        custom_steel, "solid_sphere", 0.1, (0.02, 0.02, 0.02)
    )
    tiny_steel = BodyGeometrySpec(
        "steel",
        "flat_plate",
        steel.density_kg_m3 * 0.01 * 0.01 * 0.002,
        (0.01, 0.01, 0.002),
        0.002,
    )

    return compile_two_body_slide_plan(
        steel, steel, a_spec, tiny_steel, 0.3, edge_contact=True
    )


def test_ultrasonic_receiver_retains_edge_coupling():
    from sensetwin.sensors.audio.pbr_engine.core.constants import (
        AIR_IMPEDANCE,
    )

    plan = _tiny_plan()
    assert np.min(plan.receiver.frequency_hz) > 20_000.0
    efficiency = aperture_radiation(plan.receiver, plan.cutoff_hz)
    expected = math.sqrt(AIR_IMPEDANCE * efficiency / (12 * math.pi))
    assert expected > 0.0
    assert plan.edge_pressure_per_sqrt_w == pytest.approx(expected)


def test_empty_receiver_bank_gives_zero_edge_pressure(monkeypatch):
    from group_cases import silent_member

    from sensetwin.sensors.audio.pbr_engine.physics.graph import (
        compile_assembly,
    )
    from sensetwin.sensors.audio.pbr_engine.physics.slide import mode_banks

    bank = compile_assembly(silent_member().spec).bank
    assert not len(bank.frequency_hz)
    monkeypatch.setattr(
        mode_banks, "compile_body_resonator", lambda *args, **kwargs: bank
    )
    plan = _tiny_plan()
    assert plan.receiver.frequency_hz.size == 0
    assert plan.edge_pressure_per_sqrt_w == 0.0
