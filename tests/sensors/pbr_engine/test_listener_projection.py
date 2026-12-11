"""Spatial projector attachment, parity, scaling and compact fallbacks."""
from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest

from body_cases import CASES
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    PortSpec,
    compile_assembly,
    porous_pad_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.assemble import (
    CompiledAssembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact.stages import (
    _choose_seated,
)
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    AssemblyRadiationSource,
    BodyRadiationSource,
    RadiationSource,
    combine_radiation_sources,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    cantilever_bank,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_track import (
    project_aperture,
)


def _plate_assembly(position=(0.0, 0.0, 0.0)):
    element = ElementSpec(
        "plate", "plate", "hardwood", (0.30, 0.20, 0.004),
        boundary="clamped", thickness_m=0.004,
        ports=(PortSpec("center", "point"),), max_modes=3,
        face_position=position,
    )
    return compile_assembly(AssemblySpec(
        (element,), (), contact_ports=("plate.center",)))


def _bank(source, count=1):
    return ModalBank(
        np.full(count, 100.0), np.full(count, 0.1), np.ones(count),
        np.zeros(count, dtype=complex), np.ones((1, count)),
        ("mode",) * count, np.full(count, 0.01),
        radiation_source=source,
    )


def _fallback(anchor=(0.0, 0.0, 0.0), amplitude=2.0):
    return AssemblyRadiationSource(
        apertures=(None,), offsets={"compact": 0},
        blocks=(np.ones((1, 1)),), frequencies=np.asarray([100.0]),
        fallback_amplitudes=(np.asarray([amplitude]),),
        anchors=(anchor,), mode_count=1,
    )


def _fixed(receiver):
    return lambda times: np.broadcast_to(
        np.asarray(receiver, dtype=float), np.shape(times) + (3,))


def _absolute_reference_gain(bank):
    phase = np.exp(-2j*np.pi*bank.frequency_hz/C_AIR)
    return bank.radiation_gain*phase


def test_body_bank_attaches_a_grouped_live_source():
    geometry = CASES["flat_plate"]
    bank = compile_body_resonator(
        resolve_si_material(geometry.material), geometry)
    assert isinstance(bank.radiation_source, BodyRadiationSource)
    assert isinstance(bank.radiation_source, RadiationSource)
    receiver = (0.0, 0.0, 1.0)
    np.testing.assert_allclose(
        bank.radiation_source.gain(receiver), _absolute_reference_gain(bank),
        rtol=1.0e-12, atol=1.0e-12)
    track = bank.radiation_source.gain_track(
        np.tile(receiver, (3, 1)), _fixed(receiver), 3.0)
    np.testing.assert_allclose(
        track, np.repeat(_absolute_reference_gain(bank)[:, None], 3, axis=1),
        rtol=1.0e-12, atol=1.0e-12)


def test_cantilever_bank_retains_reference_gain_and_absolute_source():
    material = resolve_si_material("steel")
    bank = cantilever_bank(
        material, (0.2, 0.02, 0.002), 0.2, 0.06, 0.0)
    assert isinstance(bank.radiation_source, BodyRadiationSource)
    np.testing.assert_allclose(
        bank.radiation_source.gain((0.0, 0.0, 1.0)),
        _absolute_reference_gain(bank), rtol=1.0e-12, atol=1.0e-12)


def test_graph_bank_and_assembly_attach_the_same_live_source():
    compiled = _plate_assembly()
    bank = compiled.bank
    assert compiled.radiation_source is bank.radiation_source
    assert isinstance(compiled.radiation_source,
                      AssemblyRadiationSource)
    np.testing.assert_allclose(
        compiled.radiation_source.gain((0.0, 0.0, 1.0)),
        _absolute_reference_gain(bank), rtol=1.0e-12, atol=1.0e-12)


def test_graph_fallback_uses_the_element_position_as_its_anchor():
    spec = porous_pad_scene()
    element = replace(spec.elements[0], face_position=(1.0, 0.0, 0.0))
    compiled = compile_assembly(replace(
        spec, elements=(element,)))
    source = compiled.radiation_source
    assert source.apertures == (None,)
    assert source.anchors == ((1.0, 0.0, 0.0),)
    np.testing.assert_allclose(
        source.gain((3.0, 0.0, 0.0)),
        compiled.bank.radiation_gain / 2.0,
        rtol=1.0e-12, atol=1.0e-12)


def test_graph_track_matches_static_projection_at_each_pose():
    source = _plate_assembly().radiation_source
    receivers = np.asarray([(0.0, 0.0, 1.0), (0.2, 0.1, 2.0),
                            (0.4, -0.1, 3.0)])
    # Use a constant pose per single-sample track to compare both APIs.
    got = np.column_stack([
        source.gain_track(receiver[None, :], _fixed(receiver), 1.0)[:, 0]
        for receiver in receivers
    ])
    want = np.column_stack([
        source.gain(receiver) for receiver in receivers
    ])
    np.testing.assert_allclose(got, want, rtol=1.0e-12, atol=1.0e-12)


def test_radiation_scale_scales_legacy_gain_and_source_together():
    compiled = _plate_assembly()
    original = compiled.radiation_source.gain((0.0, 0.0, 1.0))
    scaled = compiled.bank.with_radiation_scale(0.25)
    np.testing.assert_allclose(
        scaled.radiation_gain, compiled.bank.radiation_gain * 0.25)
    np.testing.assert_allclose(
        scaled.radiation_source.gain((0.0, 0.0, 1.0)), original * 0.25)
    np.testing.assert_allclose(
        compiled.radiation_source.gain((0.0, 0.0, 1.0)), original)


def test_combined_sources_preserve_concatenated_mode_order_and_scale():
    first = _fallback(amplitude=2.0)
    second = _fallback(anchor=(0.0, 0.0, 2.0), amplitude=4.0)
    combined = combine_radiation_sources(first, None, second)
    assert combined.mode_count == 2
    np.testing.assert_allclose(
        combined.gain((2.0, 0.0, 0.0)), (1.0, np.sqrt(2.0)))
    scaled = combined.with_scale((2.0, 0.5))
    np.testing.assert_allclose(
        scaled.gain((2.0, 0.0, 0.0)), (2.0, np.sqrt(0.5)))
    assert combine_radiation_sources(None, None) is None


def test_seated_combined_bank_concatenates_both_sources():
    free = _bank(_fallback(amplitude=2.0))
    resting = _bank(_fallback(anchor=(0.0, 0.0, 2.0), amplitude=4.0))
    combined = _choose_seated(free, resting, np.asarray([False, True]))
    assert isinstance(combined.radiation_source, RadiationSource)
    np.testing.assert_allclose(
        combined.radiation_source.gain((2.0, 0.0, 0.0)),
        (1.0, np.sqrt(2.0)))
    np.testing.assert_allclose(
        combined.radiation_gain, np.r_[free.radiation_gain,
                                      resting.radiation_gain])


def test_fallback_uses_stated_anchor_and_inverse_distance():
    source = _fallback(anchor=(1.0, 0.0, 0.0))
    assert source.gain((3.0, 0.0, 0.0))[0] == pytest.approx(1.0)
    assert source.gain((5.0, 0.0, 0.0))[0] == pytest.approx(0.5)
    fixed = np.asarray([(3.0, 0.0, 0.0), (3.0, 0.0, 0.0)])
    np.testing.assert_allclose(
        source.gain_track(fixed, lambda times: times, 2.0),
        np.asarray([[1.0, 1.0]]))
    moving = np.asarray([(3.0, 0.0, 0.0), (5.0, 0.0, 0.0)])
    with pytest.raises(ValueError, match="propagation delay"):
        source.gain_track(moving, lambda times: times, 2.0)


def test_missing_fallback_anchor_is_rejected_only_for_spatial_use():
    source = _fallback(anchor=None)
    with pytest.raises(ValueError, match="anchor"):
        source.gain((2.0, 0.0, 0.0))
    receivers = np.asarray([(2.0, 0.0, 0.0)])
    with pytest.raises(ValueError, match="anchor"):
        source.gain_track(receivers, lambda times: times, 1.0)


def test_zero_fallback_does_not_need_an_anchor():
    source = _fallback(anchor=None, amplitude=0.0)
    assert source.gain((2.0, 0.0, 0.0))[0] == 0.0
    receivers = np.asarray([(2.0, 0.0, 0.0), (3.0, 0.0, 0.0)])
    np.testing.assert_array_equal(
        source.gain_track(receivers, lambda times: times, 2.0),
        np.zeros((1, 2)))


def test_old_constructor_defaults_and_value_equality_are_preserved():
    legacy = ModalBank(
        np.asarray([100.0]), np.asarray([0.1]), np.asarray([1.0]),
        np.asarray([1.0 + 2.0j]), np.ones((1, 1)), ("mode",),
        np.asarray([0.01]),
    )
    assert legacy.radiation_source is None
    projected = replace(legacy, radiation_source=_fallback())
    assert projected == legacy
    assert "radiation_source" not in repr(legacy)
    metadata = {item.name: item for item in fields(ModalBank)}
    assert not metadata["radiation_source"].compare
    assert not metadata["radiation_source"].repr
    defaults = {item.name: item.default for item in fields(CompiledAssembly)}
    assert defaults["radiation_source"] is None


def test_static_source_projection_uses_the_same_track_operator():
    compiled = _plate_assembly()
    aperture = compiled.radiation_source.apertures[0]
    frequencies = compiled.bank.frequency_hz
    receiver = (0.25, -0.1, 1.5)
    projected = project_aperture(aperture, frequencies, receiver)
    block = compiled.radiation_source.blocks[0]
    want = np.einsum("fc,cf->f", projected, block)
    np.testing.assert_allclose(
        compiled.radiation_source.gain(receiver), want,
        rtol=1.0e-12, atol=1.0e-12)
