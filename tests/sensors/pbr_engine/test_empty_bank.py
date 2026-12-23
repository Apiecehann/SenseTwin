"""An empty bank states a silent body, never a missing one."""
from __future__ import annotations

import numpy as np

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
    JunctionSpec,
    PortSpec,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.scenes import (
    flat_plate_scene,
)

# A thick steel plate: every bending mode sits above the audio band.
_DIMS = (0.05, 0.05, 0.03)
_THICKNESS = 0.03


def _ultrasonic_plate() -> AssemblySpec:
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


def test_ultrasonic_plate_retains_its_full_oscillatory_bank():
    compiled = compile_assembly(_ultrasonic_plate())
    diagnostics = compiled.diagnostics
    bank = compiled.bank
    assert diagnostics.n_modes == diagnostics.n_coordinates > 0
    assert diagnostics.min_frequency_hz > 20_000
    assert diagnostics.truncated_fraction == 0.
    assert bank.bending_modes.all()
    assert bank.per_event_pickup_gains.shape == (1, diagnostics.n_modes)
    assert np.linalg.norm(bank.per_event_pickup_gains) > 0.
    np.testing.assert_array_equal(
        compiled.radiation_source.frequencies, bank.frequency_hz)
    assert np.any(bank.radiation_resistance > 0.)


def test_fully_constrained_beam_renders_exact_silence():
    beam = ElementSpec(
        "beam", "beam", "steel", (0.3, 0.01, 0.01),
        boundary="free", beam_basis="axial",
        ports=(PortSpec("p0", "point", position=(0.15, 0., 0.)),),
    )
    hold = JunctionSpec("hold", "glue", ("beam.p0", "Fixed.hold"))
    spec = AssemblySpec((beam,), (hold,), contact_ports=("beam.p0",))
    compiled = compile_assembly(spec)
    assert compiled.bank.per_event_pickup_gains.shape == (1, 0)
    assert compiled.free_motion.vectors.shape == (1, 0)
    pcm, meta = _render(spec, "beam.p0")
    assert pcm.shape == (4800,)
    assert np.all(pcm == 0.0)
    assert meta["modes"] == 0


def test_beam_retains_all_ultrasonic_modes():
    beam = ElementSpec(
        "beam", "beam", "steel", (0.01, 0.004, 0.004),
        boundary="free", max_modes=4,
        ports=(PortSpec("p0", "point"),),
    )
    compiled = compile_assembly(
        AssemblySpec((beam,), (), contact_ports=("beam.p0",)))
    assert compiled.bank.frequency_hz.size == 3
    assert np.all(compiled.bank.frequency_hz > 20_000)
    assert compiled.diagnostics.n_coordinates == 3


def test_free_air_plug_retains_inertial_motion_without_oscillations():
    plug = ElementSpec(
        "plug", "duct", "air", (0.02, 0.01, 0.01),
        ports=(PortSpec("end", "volume"),))
    spec = AssemblySpec((plug,), (), contact_ports=("plug.end",))
    compiled = compile_assembly(spec)
    assert compiled.bank.frequency_hz.size == 0
    assert compiled.bank.plate_wavenumbers is None
    free = compiled.free_motion
    assert free.vectors.shape == (1, 1)
    assert free.vectors[0, 0] > 0.
    np.testing.assert_array_equal(free.vectors, free.pickups)
    assert not free.pickups.flags.writeable
    assert not free.vectors.flags.writeable
    np.testing.assert_array_equal(compiled.reference.rigid, free.vectors)


def test_an_audible_plate_keeps_its_in_band_table():
    compiled = compile_assembly(flat_plate_scene())
    frequencies = compiled.bank.frequency_hz
    assert frequencies.size == 12
    assert np.all(frequencies > 0.0)
    assert np.all(frequencies <= 8000.0)
