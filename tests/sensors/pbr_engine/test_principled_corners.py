"""Acoustic responses at extreme material settings."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine import (
    BodyGeometrySpec,
    CausalSceneObservation,
    DiscreteStrikeEvent,
    PrincipledAcousticKnobs,
    SIMaterialPrior,
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine import distributed_contact as dc
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    plate_work_fraction,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    aperture_radiation,
    compile_two_body_slide_plan,
)

SR = 48000


def _extreme_corners():
    """The seven hand-picked knob corners plus 25 seeded random draws."""
    corners = [
        PrincipledAcousticKnobs(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        PrincipledAcousticKnobs(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
        PrincipledAcousticKnobs(
            1, 1, 0, 0, 1, 0, 0.2, 0, 0, 0, 0.9
        ),  # ultra-ringing thin metal
        PrincipledAcousticKnobs(
            0, 0, 1, 1, 0, 1, 1.0, 0, 0, 0, 0.0
        ),  # ultra-damped soft foam
        PrincipledAcousticKnobs(
            0.5, 0.5, 0.9, 0.1, 0.5, 0.0, 0.0, 1.0, 0, 0, 0
        ),  # max viscosity liquid
        PrincipledAcousticKnobs(
            0.6, 0.4, 0.3, 0.6, 0.6, 0.2, 0.4, 0, 1.0, 0, 0
        ),  # max coarse gravel
        PrincipledAcousticKnobs(
            0.8, 0.5, 0.1, 0.2, 0.8, 0.0, 0.3, 0, 0, 1.0, 0.7
        ),  # max fracture shell
    ]

    def optional():
        return 0.0 if rng.random() < 0.5 else float(rng.uniform(0.01, 1.0))

    rng = np.random.default_rng(777)
    for _ in range(25):
        corners.append(
            PrincipledAcousticKnobs(
                rigidity=float(rng.uniform(0.0, 1.0)),
                density=float(rng.uniform(0.0, 1.0)),
                internal_damping=float(rng.uniform(0.0, 1.0)),
                surface_roughness=float(rng.uniform(0.0, 1.0)),
                contact_hardness=float(rng.uniform(0.0, 1.0)),
                porosity_fibrous=float(rng.uniform(0.0, 1.0)),
                friction=float(rng.uniform(0.0, 1.0)),
                fluid_viscosity=optional(),
                granular_coarseness=optional(),
                fracture_toughness=optional(),
                shell_hollowness=float(rng.uniform(0.0, 1.0)),
            )
        )
    return corners


def _corner_body(knobs, index):
    """The fuzz material and flat plate a knob corner is probed through."""
    material = knobs.to_si_material(name=f"fuzz_{index}")
    h_m = max(
        0.0005,
        0.15
        * SIMaterialPrior.aspect_ratio_for_hollowness(
            knobs.shell_hollowness
        ),
    )
    dims = (0.15, 0.12, h_m)
    mass = max(1e-3, material.density_kg_m3 * math.prod(dims))
    return material, dims, mass, h_m


def _hardwood_wall():
    """The hardwood plate every fuzz corner is struck against."""
    wall = resolve_si_material("hardwood")
    wall_spec = BodyGeometrySpec(
        wall.name, "flat_plate", 0.5, (0.20, 0.15, 0.015), 0.015
    )
    return wall, wall_spec


def _probe_modal_bank(knobs, index):
    material, dims, mass, h_m = _corner_body(knobs, index)
    body = BodyGeometrySpec(material.name, "flat_plate", mass, dims, h_m)
    bank = compile_body_resonator(material, body)
    assert np.all(np.isfinite(bank.frequency_hz)) and np.all(
        np.isfinite(bank.rt60_s)
    )


def _probe_hertz_contact(knobs, index):
    material, dims, mass, h_m = _corner_body(knobs, index)
    body = BodyGeometrySpec(material.name, "flat_plate", mass, dims, h_m)
    wall, wall_spec = _hardwood_wall()
    plan = compile_two_body_impact_plan(
        material,
        wall,
        body,
        wall_spec,
        [ImpactEvent(0.02, 0.6, (0.0, 0.0, 0.0), 0.01)],
    )
    assert len(plan.contacts) == 1 and math.isfinite(
        plan.contacts[0].law.k_hertz
    )


def _probe_slide_plan(knobs, index):
    material, dims, mass, h_m = _corner_body(knobs, index)
    body = BodyGeometrySpec(material.name, "flat_plate", mass, dims, h_m)
    wall, wall_spec = _hardwood_wall()
    splan = compile_two_body_slide_plan(
        material, wall, body, wall_spec, material.mu_dynamic
    )
    assert math.isfinite(splan.cutoff_hz) and math.isfinite(
        splan.pressure_per_sqrt_w
    )


def _probe_panel_radiation(knobs, index):
    material, dims, mass, _ = _corner_body(knobs, index)
    bank = compile_body_resonator(
        material,
        BodyGeometrySpec(
            material.name, "flat_table", mass, dims, dims[2], "free"
        ),
    )
    assert math.isfinite(aperture_radiation(bank, 500.0))


def _probe_plate_work_fraction(knobs, index):
    material, _, _, h_m = _corner_body(knobs, index)
    assert 0.0 <= plate_work_fraction(material, h_m, 200.0) <= 1.0


def _probe_joint_panel_pressure(knobs, index):
    n = int(0.10 * SR)
    pw = np.full(n, 0.02, dtype=np.float64)
    vel = np.full(n, 0.15, dtype=np.float64)
    load = np.full(n, 4.0, dtype=np.float64)
    wall = resolve_si_material("hardwood")
    material, dims, mass, _ = _corner_body(knobs, index)
    obs_j = CausalSceneObservation(
        "joint_lugre_and_seal",
        0.10,
        n,
        seed=index,
        joint_submode="hinge",
        primary_material=wall.name,
        secondary_material=wall.name,
        mass_kg=mass,
        specimen_dims_m=dims,
        contact_mu=material.mu_dynamic,
        slip_speed_48k=vel,
        load_n_48k=load,
        power_w_48k=pw,
    )
    yj = dc.joint_panel_pressure(obs_j, material, wall, pw, SR)
    assert yj.shape == (n,) and np.all(np.isfinite(yj))


def _probe_compliant_rubbing(knobs, index):
    n = int(0.10 * SR)
    pw = np.full(n, 0.02, dtype=np.float64)
    vel = np.full(n, 0.15, dtype=np.float64)
    load = np.full(n, 4.0, dtype=np.float64)
    wall = resolve_si_material("hardwood")
    material, dims, mass, h_m = _corner_body(knobs, index)
    body = BodyGeometrySpec(material.name, "flat_plate", mass, dims, h_m)
    bank = compile_body_resonator(material, body)
    obs_j = CausalSceneObservation(
        "joint_lugre_and_seal",
        0.10,
        n,
        seed=index,
        joint_submode="hinge",
        primary_material=wall.name,
        secondary_material=wall.name,
        mass_kg=mass,
        specimen_dims_m=dims,
        contact_mu=material.mu_dynamic,
        slip_speed_48k=vel,
        load_n_48k=load,
        power_w_48k=pw,
    )
    yr = dc.compliant_rubbing(
        obs_j, material, pw, SR, seed=index, bank=bank, wall=wall
    )
    assert yr.shape == (n,) and np.all(np.isfinite(yr))


def _probe_liquid_entry(knobs, index):
    n = int(0.10 * SR)
    imp = np.zeros(n, dtype=np.float64)
    imp[480] = 0.5
    material = knobs.to_si_material(name=f"fuzz_{index}")
    yl = dc.liquid_entry(
        imp, 0.0025, material.density_kg_m3, material.viscosity_cst, SR
    )
    assert yl.shape == (n,) and np.all(np.isfinite(yl))


def _probe_grain_response(knobs, index):
    material = knobs.to_si_material(name=f"fuzz_{index}")
    wall = resolve_si_material("hardwood")
    tau_g, cut_g, freq_g, rt_g = dc.grain_response(
        material, wall, 0.18, 0.004, SR, 0.4, 1.0
    )
    assert (
        math.isfinite(tau_g)
        and math.isfinite(cut_g)
        and np.all(np.isfinite(freq_g))
        and np.all(np.isfinite(rt_g))
    )


def _probe_grain_impacts(knobs, index):
    n = int(0.10 * SR)
    wall = resolve_si_material("hardwood")
    material = knobs.to_si_material(name=f"fuzz_{index}")
    yg = dc.grain_impacts(
        [DiscreteStrikeEvent(0.02, 0.001, event_role="grain")],
        n,
        SR,
        material,
        wall,
        0.18,
        0.004,
        1.0,
        0.186,
    )
    assert yg.shape == (n,) and np.all(np.isfinite(yg))


@pytest.mark.parametrize(
    "probe",
    [
        _probe_modal_bank,
        _probe_hertz_contact,
        _probe_slide_plan,
        _probe_panel_radiation,
        _probe_plate_work_fraction,
        _probe_joint_panel_pressure,
        _probe_compliant_rubbing,
        _probe_liquid_entry,
        _probe_grain_response,
        _probe_grain_impacts,
    ],
    ids=[
        "modal-bank",
        "hertz-contact",
        "slide-plan",
        "panel-radiation",
        "plate-work-fraction",
        "joint-panel-pressure",
        "compliant-rubbing",
        "liquid-entry",
        "grain-response",
        "grain-impacts",
    ],
)
def test_extreme_knob_corner_stays_finite_and_bounded(probe):
    """One downstream quantity per case; every corner must keep it in range."""
    for index, knobs in enumerate(_extreme_corners()):
        probe(knobs, index)
