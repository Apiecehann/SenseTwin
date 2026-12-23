import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    _slide_plate_efficiency,
    compile_two_body_slide_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import _table_modes
from sensetwin.sensors.audio.pbr_engine.physics.contact import (
    reduced_modulus,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from metadata_fixtures import extracted, observation
from physical_fixtures import renderer as renderer


def _translation_poses():
    poses = np.zeros((10, 2, 7))
    poses[:, :, 6] = 1.0
    poses[:, :, 0] = np.arange(10)[:, None] * 0.003
    return poses


def test_table_translation_yields_the_measured_slip_speed(tmp_path):
    blocks = extracted(tmp_path, 7, _translation_poses(), [])
    assert blocks.support_table_material
    assert blocks.slip_speed_48k[-1] == pytest.approx(0.3, rel=0.001)


def test_wall_translation_uses_the_table_as_slide_surface(tmp_path):
    wall = extracted(tmp_path, 8, _translation_poses(), [])
    assert (
        wall.slide_surface_material
        == wall.support_table_material
        != wall.secondary_material
    )


def test_rolling_arm_partitions_recoverable_normal_work():
    m, wood = material("phenolic_sphere"), material("hardwood")
    sphere = BodyGeometrySpec(m, "solid_sphere", 0.3, (0.03,) * 3)
    table = BodyGeometrySpec(wood, "flat_table", 20.0, (1.0, 0.65, 0.035))

    def plan(arm):
        return compile_two_body_slide_plan(
            m, wood, sphere, table, 0.45, rolling=True, rolling_friction_m=arm
        )

    short, long = plan(0.0001), plan(0.001)
    assert (
        0 < long.normal_pressure_per_sqrt_w < short.normal_pressure_per_sqrt_w
    )
    arm = short.roughness_m * math.sqrt(1 - short.bump_slope**2)
    ratio = math.hypot(arm, 0.0001) / math.hypot(arm, 0.001)
    assert (
        long.normal_pressure_per_sqrt_w / short.normal_pressure_per_sqrt_w
        == pytest.approx(ratio)
    )
    assert 2 * math.pi * short.normal_pressure_per_sqrt_w**2 < AIR_IMPEDANCE


def _free_block_slide():
    """A free hardwood block on a hardwood table with a slide plan builder."""
    wood = material("hardwood")
    block = BodyGeometrySpec(wood, "solid_block", 0.1, (0.05, 0.04, 0.04))
    table = BodyGeometrySpec(wood, "flat_table", 16.38, (1.0, 0.65, 0.035))

    def slide_plan(b=block, t=table, **motion):
        return compile_two_body_slide_plan(wood, wood, b, t, 0.2, **motion)

    return wood, block, table, slide_plan


def test_free_block_traction_projects_table_modes():
    wood, block, table, slide_plan = _free_block_slide()
    free = slide_plan()
    normal = compile_body_resonator(wood, table)
    nodes, weights = np.polynomial.legendre.leggauss(16)

    def average(phase):
        return 0.5 * (weights @ np.cos(0.5 * phase * nodes))

    for i, (m, n, hz) in enumerate(_table_modes(wood, table)):
        # The bank's frequencies come from the table's scene; this helper
        # re-derives them independently, so agree to a rounding error.
        assert hz == pytest.approx(normal.frequency_hz[i], rel=1.0e-12)
        # Average the plane wave on the rectangular face by Gaussian
        # quadrature and average the two orthogonal moment drives in power.
        kx, ky = m * math.pi / table.dims_m[0], n * math.pi / table.dims_m[1]
        l, w, _ = block.dims_m
        footprint = abs(average(kx * l) * average(ky * w))
        moment = table.dims_m[2] * math.hypot(kx, ky) / math.sqrt(8)
        projection = footprint * math.hypot(
            moment, math.sqrt(2) * free.roughness_m / math.sqrt(l * w)
        )
        assert free.receiver.gain_rad[i] / normal.gain_rad[i] == pytest.approx(
            projection, rel=1e-12
        )


def test_traction_projection_sets_the_structural_share():
    wood, block, table, slide_plan = _free_block_slide()
    free = slide_plan()
    normal = compile_body_resonator(wood, table)
    # The same projected modal energy must reach the pressure allocation.
    band = 1 / (1 + (normal.frequency_hz / free.cutoff_hz) ** 8)
    c2 = (band @ free.receiver.radiation_magnitude**2) / (
        band @ normal.radiation_magnitude**2
    )
    impedance = math.sqrt(reduced_modulus(wood, wood) * wood.density_kg_m3)
    local = 4 * AIR_IMPEDANCE * impedance / (AIR_IMPEDANCE + impedance) ** 2
    bending = (
        (1 - local) * _slide_plate_efficiency(wood, table, free.cutoff_hz) * c2
    )
    assert free.structural_share == pytest.approx(bending / (local + bending))


def _thin_table(block, table):
    return dict(
        t=replace(
            table,
            dims_m=(1.0, 0.65, 0.01),
            mass_kg=table.mass_kg * 0.01 / 0.035,
        )
    )


def _wide_block(block, table):
    return dict(b=replace(block, dims_m=(0.14, 0.12, 0.04)))


@pytest.mark.parametrize(
    "change", [_thin_table, _wide_block], ids=["thin-table", "wide-block"]
)
def test_contact_geometry_lowers_structural_power(change):
    wood, block, table, slide_plan = _free_block_slide()
    free = slide_plan()

    def structural_power(plan):
        return plan.pressure_per_sqrt_w**2 * plan.structural_share

    changed = slide_plan(**change(block, table))
    assert 0 < structural_power(changed) < structural_power(free)


@pytest.mark.parametrize(
    "motion",
    [dict(guided=True), dict(rolling=True)],
    ids=["guided", "rolling"],
)
def test_slide_motion_keeps_the_normal_receiver(motion):
    wood, block, table, slide_plan = _free_block_slide()
    normal = compile_body_resonator(wood, table)
    plan = slide_plan(**motion)
    np.testing.assert_array_equal(plan.receiver.gain_rad, normal.gain_rad)
    assert plan.pressure_credit_per_w is None


def _free_block_trace(renderer):
    """A principled slide trace that only pays for its own credit."""
    _, _, _, slide_plan = _free_block_slide()
    free = slide_plan()
    obs = observation("wood", [])
    t = np.arange(6000) / SR
    power = np.where((t < 0.035) | (t > 0.075), 0.04, 0.0)
    speed = 0.2 + t

    def trace(n):
        return renderer._principled_slide(obs, free, speed[:n], power[:n], 73)

    return trace, trace(len(t)), free, power


def test_slide_trace_spends_only_its_credit(renderer):
    from scipy.signal import welch

    trace, pressure, free, power = _free_block_trace(renderer)
    assert np.any(pressure)
    n = len(power)
    speed = 0.2 + np.arange(n) / SR
    obs = observation("wood", [])
    half = renderer._principled_slide(obs, free, speed, 0.5 * power, 73)
    np.testing.assert_allclose(
        half, pressure / math.sqrt(2), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(trace(2073), pressure[:2073])

    metered = replace(obs, n_samples=n, duration_s=n / SR, power_w_48k=power)
    pcm, meta = renderer._finalize_pressure(pressure, metered)
    expected = pressure.astype(np.float32)
    np.testing.assert_array_equal(pcm, expected)
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert GLOBAL_MIC_GAIN * np.max(np.abs(pcm)) <= 1.0

    budget = meta["pressure_budget"]
    assert budget["clipped"] is False
    source_energy = 4 * math.pi * np.sum(pressure**2) / (AIR_IMPEDANCE * SR)
    pcm_energy = (
        4 * math.pi * np.sum(pcm.astype(float) ** 2) / (AIR_IMPEDANCE * SR)
    )
    assert budget["source_reference_energy_j"] == pytest.approx(
        pcm_energy, rel=1e-15
    )
    assert budget["credited_work_j"] == pytest.approx(
        np.sum(power) / SR, rel=1e-15
    )
    assert 0.0 < source_energy <= budget["credited_work_j"] * (1 + 1e-12)

    texture = renderer._principled_slide(
        obs,
        replace(free, structural_share=0.0, click_share=0.0),
        speed,
        power,
        73,
    )
    freq, psd = welch(texture, SR, nperseg=2048)
    assert freq[psd.argmax()] >= 50
    assert psd[freq < 50].sum() < 0.05 * psd.sum()


def test_slide_trace_is_prefix_exact(renderer):
    trace, y, _, _ = _free_block_trace(renderer)
    np.testing.assert_array_equal(trace(2073), y[:2073])
