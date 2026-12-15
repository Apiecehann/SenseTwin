"""An empty bank states a silent body, never a missing one."""
from __future__ import annotations

import numpy as np
import pytest

from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    PortSpec,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.scenes import (
    flat_plate_scene,
)

# A cubic steel plate: every bending mode sits above the audio band.
_DIMS = (0.05, 0.05, 0.03)
_THICKNESS = 0.03


def _silent_plate() -> AssemblySpec:
    return flat_plate_scene(material="steel", dims_m=_DIMS,
                            thickness_m=_THICKNESS)


def _render(spec: AssemblySpec, port_id: str):
    contact = ContactRecord(
        time_s=0.005, port_b=port_id, normal=(0.0, 0.0, -1.0))
    observation = CausalSceneObservation(
        mechanism_kind="assembly_impact",
        duration_s=4800 / SR,
        n_samples=4800,
        seed=0,
        primary_material="steel",
        mass_kg=0.05,
        assembly_spec=spec,
        events=[DiscreteStrikeEvent(
            0.005, 0.01, 1.0, 0.0003, contact=contact)],
    )
    return make_renderer().render_stream_window(observation)


def test_a_plate_with_no_audible_mode_states_an_empty_bank():
    compiled = compile_assembly(_silent_plate())
    diagnostics = compiled.diagnostics
    assert compiled.bank.frequency_hz.size == 0
    assert diagnostics.n_modes == 0
    assert diagnostics.n_coordinates > 0
    assert diagnostics.truncated_fraction == pytest.approx(1.0)
    assert not compiled.bank.bending_modes.any()


def test_a_silent_bank_states_no_surface():
    compiled = compile_assembly(_silent_plate())
    assert compiled.bank.plate_wavenumbers is None
    assert compiled.bank.per_event_pickup_gains.shape == (1, 0)


def test_an_empty_bank_renders_exact_silence():
    pcm, meta = _render(_silent_plate(), "plate.p0")
    assert pcm.shape == (4800,)
    assert np.all(pcm == 0.0)
    assert meta["modes"] == 0


def test_a_beam_with_no_audible_mode_states_an_empty_bank():
    beam = ElementSpec(
        "beam", "beam", "steel", (0.01, 0.004, 0.004),
        boundary="free", max_modes=4,
        ports=(PortSpec("p0", "point"),),
    )
    compiled = compile_assembly(
        AssemblySpec((beam,), (), contact_ports=("beam.p0",)))
    assert compiled.bank.frequency_hz.size == 0
    assert compiled.diagnostics.n_coordinates == 3


def test_a_body_with_no_restoring_force_renders_silence():
    """A perfect absorber states no mode and irradiates nothing."""
    plate = ElementSpec(
        "plate", "plate", "steel", _DIMS, boundary="free",
        thickness_m=_THICKNESS, rigid_body=True,
        ports=(PortSpec("p0", "point"),),
    )
    spec = AssemblySpec((plate,), (), contact_ports=("plate.p0",))
    compiled = compile_assembly(spec)
    assert compiled.bank.frequency_hz.size == 0
    assert compiled.diagnostics.n_coordinates > 0
    assert compiled.diagnostics.n_modes == 0
    pcm, meta = _render(spec, "plate.p0")
    assert np.all(pcm == 0.0)
    assert meta["modes"] == 0


def test_an_audible_plate_keeps_its_in_band_table():
    compiled = compile_assembly(flat_plate_scene())
    frequencies = compiled.bank.frequency_hz
    assert frequencies.size == 12
    assert np.all(frequencies > 0.0)
    assert np.all(frequencies <= 8000.0)
