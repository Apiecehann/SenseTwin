"""Two panels joined along an edge pass work; the rim joint could not.

A plate compiles its bending basis on shapes that vanish on the rim, so a seam
that ties two panels at their edge had no channel to carry work: with no
junction the assembly is the two panels independently, and the struck panel's
pressure never reaches the second one. A named boundary line port now states a
static constraint coordinate, and a ``glue`` whose two ports are both line
ports matches channel for channel, because both panels declare the same edge
geometry and so sample the same points. The seam itself adds no stiffness, no
damping and no channel mapping; the kinematic tie is the whole joint.

These tests render the seam and read the three facts a coordinate has to earn
on the way to a bank: the unbound assembly is bit-identical to having no
second panel, the glued seam moves the receiver's pressure by a structural
amount rather than by numerical noise, and the connected render stays passive
and inside headroom.
"""
from __future__ import annotations

import numpy as np

from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    SR,
)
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
from sensetwin.sensors.audio.pbr_engine.render.constants import (
    GLOBAL_MIC_GAIN,
)

# Half a second at 48 kHz: a 2 Hz bin separates the panels' lowest modes.
_SAMPLES = 24000
# The strike work an observation declares; the render's input for passivity.
_ENERGY_J = 0.01
_EDGE = PortSpec("edge", "line", position=(0.0, 0.10, 0.0),
                 direction=(1.0, 0.0, 0.0), length_m=0.30)


def _panel(name: str, thickness: float, *ports: PortSpec) -> ElementSpec:
    """One panel of the pair, struck at its centre."""
    return ElementSpec(
        name, "plate", "hardwood", (0.30, 0.20, thickness),
        boundary="simply_supported", thickness_m=thickness,
        ports=(PortSpec("hit", "point"),) + ports, max_modes=4)


def _seam(connected: bool, edges: bool = True,
          second: bool = True) -> AssemblySpec:
    """The two panels, with or without the edge ports and the joint."""
    first = _panel("a", 0.004, *((_EDGE,) if edges else ()))
    elements = [first]
    if second:
        second_edge = (_EDGE,) if edges else ()
        elements.append(_panel("b", 0.005, *second_edge))
    joints = (JunctionSpec("seam", "glue", ("a.edge", "b.edge")),) \
        if connected else ()
    return AssemblySpec(tuple(elements), joints, contact_ports=("a.hit",),
                        name="seam_pair")


def _observation(spec: AssemblySpec) -> CausalSceneObservation:
    contact = ContactRecord(time_s=0.005, port_b="a.hit",
                            normal=(0.0, 0.0, -1.0))
    return CausalSceneObservation(
        mechanism_kind="assembly_impact", duration_s=_SAMPLES / SR,
        n_samples=_SAMPLES, seed=0, primary_material="hardwood",
        mass_kg=0.05, assembly_spec=spec,
        events=[DiscreteStrikeEvent(0.005, _ENERGY_J, 1.0, 0.0003,
                                    contact=contact)])


def _render(spec: AssemblySpec) -> np.ndarray:
    pcm, _ = make_renderer().render_stream_window(_observation(spec))
    return pcm.astype(float)


def _peak(pcm: np.ndarray) -> float:
    return float(np.max(np.abs(pcm)))


def _spectrum(pcm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (np.abs(np.fft.rfft(pcm)),
            np.fft.rfftfreq(len(pcm), 1.0 / SR))


def _receiver_pickups(spec: AssemblySpec) -> np.ndarray:
    """The seam's pickup per mode labelled as the second panel's."""
    bank = compile_assembly(spec).bank
    return np.asarray([
        pickup for label, pickup in zip(bank.labels,
                                        bank.per_event_pickup_gains[0])
        if label.startswith("b:")
    ], dtype=float)


def test_an_unbound_seam_renders_exactly_as_no_second_panel():
    """No junction names the edge, so the receiver carries no work."""
    unbound = _render(_seam(connected=False))
    assert np.array_equal(unbound, _render(_seam(False, edges=False)))
    assert np.array_equal(unbound, _render(_seam(False, second=False)))
    second = _receiver_pickups(_seam(connected=False))
    assert second.size > 0 and np.all(second == 0.0)
    assert compile_assembly(_seam(False)).diagnostics.n_coordinates == 8


def test_a_glued_seam_moves_the_receiver():
    """The seam's line ports match channel for channel and carry the drive."""
    unbound = _render(_seam(connected=False))
    connected = _render(_seam(connected=True))
    assert not np.array_equal(connected, unbound)
    difference = connected - unbound
    assert _peak(difference) / _peak(unbound) > 1.0e-3
    bank = compile_assembly(_seam(connected=True)).bank
    spectrum, frequencies = _spectrum(difference)
    peak_hz = float(frequencies[int(np.argmax(spectrum))])
    other = compile_assembly(_seam(connected=False)).bank.frequency_hz
    modes = np.concatenate((bank.frequency_hz, other))
    assert float(np.min(np.abs(modes - peak_hz))) <= SR / difference.size
    assert peak_hz < float(np.median(bank.frequency_hz))
    assert np.any(_receiver_pickups(_seam(connected=True)) != 0.0)


def test_the_seam_stays_passive_and_inside_headroom():
    pcm = _render(_seam(connected=True))
    bank = compile_assembly(_seam(connected=True)).bank
    damping = 2.0 * bank.mass_kg * np.log(1000.0) / bank.rt60_s
    radiated = 4.0 * np.pi * np.abs(bank.radiation_gain) ** 2 / AIR_IMPEDANCE
    assert np.all(radiated <= damping * (1.0 + 1.0e-12))
    radiated_j = (4.0 * np.pi * np.sum(pcm.astype(float) ** 2)
                  / (AIR_IMPEDANCE * SR))
    assert 0.0 < radiated_j < _ENERGY_J
    assert np.all(np.isfinite(pcm))
    assert GLOBAL_MIC_GAIN * np.max(np.abs(pcm)) < 1.0
