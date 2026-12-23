import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent,
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    compile_two_body_slide_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from metadata_fixtures import extracted
from physical_fixtures import renderer as renderer

_WALL_WIDTH, _WALL_HEIGHT, _WALL_THICK = 0.36, 0.18, 0.035


def _wall_points():
    width, height = _WALL_WIDTH, _WALL_HEIGHT
    return [
        (0, 0, -height / 2),
        (0, -0.015, -0.0686),
        (0, -0.025, -0.0686),
        (0, 0, height / 2),
        (width / 2, 0, height / 2),
    ]


def _wall_bank(stock, thickness, bench, strikes=None):
    width, height = _WALL_WIDTH, _WALL_HEIGHT
    wall = BodyGeometrySpec(
        stock,
        "fixed_wall",
        stock.density_kg_m3 * width * height * thickness,
        (width, height, thickness),
        support_boundary="fixed_static",
    )
    return compile_body_resonator(
        stock, wall, bench, _wall_points() if strikes is None else strikes
    )


def test_wall_face_packing_keeps_world_axes():
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
        body_geometry,
    )

    wood = material("hardwood")
    # Height can exceed width. Preserve the world axes when packing the face.
    shape, dims, _, _ = body_geometry(
        dict(role="wall"),
        dict(wall_size_m=(0.18, 0.02, 0.36)),
        None,
        wood.name,
    )
    assert (shape, dims) == ("fixed_wall", (0.18, 0.36, 0.02))


def test_wall_panel_modes_match_a_slender_beam():
    wood, steel = material("hardwood"), material("steel")
    table = BodyGeometrySpec(wood, "flat_table", 16.38, (1.0, 0.65, 0.035))
    height, h = _WALL_HEIGHT, _WALL_THICK
    points = _wall_points()
    fixed = _wall_bank(steel, h, table)
    hardwood = _wall_bank(wood, h, table)
    for stock, b in ((wood, hardwood), (steel, fixed)):
        # Independent slender-beam estimate; shear and free transverse
        # curvature shift the finite-width panel's fundamental.
        beam = (
            1.875104**2
            * h
            * stock.wave_speed_m_s
            / (2 * math.pi * math.sqrt(12) * height**2)
        )
        assert b.frequency_hz[0] == pytest.approx(beam, rel=0.13)
        # The half patch above the clamp moves less than the next patch.
        foot, near = abs(b.per_event_pickup_gains[:2, 0])
        assert 0 < foot < near
        np.testing.assert_array_equal(
            b.per_event_pickup_gains[1], b.per_event_pickup_gains[2]
        )
        np.testing.assert_array_equal(
            _wall_bank(stock, h, table, points[:2]).per_event_pickup_gains,
            b.per_event_pickup_gains[:2],
        )
        assert (
            0.01
            < abs(
                b.per_event_pickup_gains[1, 0] / b.per_event_pickup_gains[3, 0]
            )
            < 0.14
        )
        # The second (twisting) mode vanishes on the centreline and moves
        # the free corner, unlike the symmetric fundamental.
        assert abs(b.per_event_pickup_gains[3, 1]) < (
            1e-7 * abs(b.per_event_pickup_gains[4, 1])
        )
        assert 0.01 < b.rt60_s[0] < _wall_bank(stock, h, None).rt60_s[0]
        emission = (2 * math.pi / AIR_IMPEDANCE) * (
            b.gain_rad**2 + b.quadrature_gain**2
        )
        damping = 2 * b.mass_kg * np.log(1000) / b.rt60_s
        assert np.sum(emission / damping) <= 1 + 1e-12
    assert 500 < hardwood.frequency_hz[0] < fixed.frequency_hz[0] < 1000
    assert 0.03 < fixed.rt60_s[0] < 0.12


def test_a_resting_wall_loses_energy_into_the_table():
    wood = material("hardwood")
    table = BodyGeometrySpec(wood, "flat_table", 16.38, (1.0, 0.65, 0.035))
    h = _WALL_THICK
    bank = _wall_bank(wood, h, table)
    assert bank.rt60_s[0] < _wall_bank(wood, h, None).rt60_s[0]


def test_wall_strip_pickup_matches_clamped_free_beam():
    steel = material("steel")
    height, h = _WALL_HEIGHT, _WALL_THICK
    # Compare patch means on a thin isotropic strip, clipping at both ends.
    strip = replace(steel, poisson=0.0)
    slender = _wall_bank(strip, h / 8, None)
    beta = 1.875104

    def cantilever(u):
        v = beta * u
        return (
            math.cosh(v)
            - math.cos(v)
            - (math.cosh(beta) + math.cos(beta))
            / (math.sinh(beta) + math.sin(beta))
            * (math.sinh(v) - math.sin(v))
        )

    from scipy.integrate import quad

    def patch(u):
        radius = (h / 8) / (2 * height)
        low, high = max(0.0, u - radius), min(1.0, u + radius)
        return quad(cantilever, low, high)[0] / (high - low)

    gains = slender.per_event_pickup_gains[:, 0]
    ratio = patch(0.5 - 0.0686 / height) / patch(1.0)
    assert abs(gains[1] / gains[3]) == pytest.approx(ratio, rel=0.025)


def test_backed_shear_port_stays_below_a_piston():
    rubber, wood = material("vulcanized_rubber"), material("hardwood")
    block = BodyGeometrySpec(wood, "solid_block", 0.065, (0.05, 0.05, 0.04))
    pad = BodyGeometrySpec(
        rubber,
        "flat_plate",
        1.4,
        (0.4, 0.4, 0.008),
        0.008,
        "fixed_static",
        is_static=True,
    )
    plan = compile_two_body_impact_plan(
        wood, rubber, block, pad, [ImpactEvent(0.02, 0.8)]
    )
    bank = plan.body_b
    area = math.pi * (block.radius_m + 0.008) ** 2
    piston = (
        RHO_AIR * area * (4 / math.pi**2) / (2 * math.pi * bank.mass_kg[0])
    )
    (port,) = plan.contacts[0].volume_radiators
    assert (
        0
        < port.pressure_per_n
        < (piston * rubber.poisson * 0.008 / math.sqrt(area / math.pi))
    )


def test_slider_radiation_grows_with_surface_roughness():
    wood, stone = material("hardwood"), material("mineral_stone")
    block = BodyGeometrySpec(wood, "solid_block", 0.065, (0.05, 0.05, 0.04))
    platform = BodyGeometrySpec(
        stone, "solid_block", 14.0, (0.28, 0.19, 0.10), is_static=True
    )

    def slide(roughness):
        return compile_two_body_slide_plan(
            wood,
            replace(stone, surface_roughness_m=roughness),
            block,
            platform,
            0.18,
        )

    smooth, rough = slide(0.00001), slide(0.0008)
    assert smooth.pressure_per_sqrt_w < rough.pressure_per_sqrt_w
    assert 4 * math.pi * rough.pressure_per_sqrt_w**2 < AIR_IMPEDANCE


def _tread_observation(tmp_path):
    poses = np.zeros((10, 2, 7))
    poses[:, :, 6] = 1.0
    poses[:, 0, 1] = np.arange(10) * 0.032
    event = dict(energy_j=0.01, v_impact_m_s=0.3)
    return extracted(
        tmp_path,
        14,
        poses,
        [
            dict(event, time_s=0.01, kind="tread5_landing"),
            dict(event, time_s=0.07, kind="landing"),
        ],
    )


def test_tread_landing_keeps_contact_stiffness(tmp_path):
    obs = _tread_observation(tmp_path)
    assert [e.contact_kd for e in obs.events] == [1000.0, 1000.0]


def test_tread_contact_yields_a_fast_pad_shear_bank(tmp_path):
    obs = _tread_observation(tmp_path)
    a, b, _ = PBRPhysicalRenderer._contact_geometry(obs)
    bank = compile_body_resonator(
        b.material_prior, b, contact_load=(a, a.material_prior)
    )
    assert bank.labels == ("pad_shear",) and bank.frequency_hz[0] > 100
    assert bank.rt60_s[0] < 0.08
