"""Physical properties of a compiled assembly.

Passivity, port reciprocity, damping and the audio-band mask.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, PI,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    JunctionSpec,
    PortSpec,
    compile_assembly,
    double_panel,
    sealed_box_lid,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.reduce import (
    keep_in_band,
)


def test_radiation_stays_below_the_modal_damping_budget():
    bank = compile_assembly(sealed_box_lid()).bank
    gamma = np.log(1000.0) / bank.rt60_s
    damping = 2.0 * bank.mass_kg * gamma
    radiated = 4.0 * PI * bank.radiation_magnitude ** 2 / AIR_IMPEDANCE
    assert np.all(radiated <= damping * (1.0 + 1.0e-12))


def test_port_mobility_is_reciprocal():
    base = sealed_box_lid()
    lid = replace(
        base.elements[0],
        ports=base.elements[0].ports
        + (PortSpec("corner", "point", position=(0.10, 0.06, 0.0)),),
    )
    spec = AssemblySpec(
        (lid, base.elements[1]), base.junctions,
        contact_ports=("lid.center", "lid.corner"),
    )
    bank = compile_assembly(spec).bank
    omega = 2.0 * PI * 300.0
    omega_k = 2.0 * PI * bank.frequency_hz
    denominator = (omega_k ** 2 - omega ** 2
                   + 1j * bank.loss_eta * omega_k * omega)
    mobility = (bank.per_event_pickup_gains
                * (1.0 / denominator)) @ bank.per_event_pickup_gains.T
    scale = max(abs(mobility[0, 1]), abs(mobility[1, 0]))
    assert abs(mobility[0, 1] - mobility[1, 0]) <= 1.0e-9 * max(scale, 1.0)


def test_a_spring_dashpot_shortens_the_relative_mode():
    base = double_panel()
    damped = AssemblySpec(
        base.elements,
        (replace(base.junctions[0], damping_ns_m=50.0),),
        contact_ports=base.contact_ports,
    )
    assert (float(np.mean(compile_assembly(damped).bank.rt60_s))
            < float(np.mean(compile_assembly(base).bank.rt60_s)))


def test_ground_junction_is_reported():
    base = sealed_box_lid()
    spec = AssemblySpec(
        base.elements,
        base.junctions + (JunctionSpec("hold", "ground", ("lid.center",)),),
        contact_ports=base.contact_ports,
    )
    compiled = compile_assembly(spec)
    assert compiled.diagnostics.grounded is True


def test_band_mask_drops_dc_and_ultrasound():
    frequencies = np.asarray([0.0, 100.0, 25_000.0])
    mask = keep_in_band(frequencies)
    np.testing.assert_array_equal(mask, [False, True, False])


def test_mode_cap_keeps_the_lowest_modes():
    frequencies = np.asarray([100.0, 200.0, 300.0])
    mask = keep_in_band(frequencies, max_modes=1)
    np.testing.assert_array_equal(mask, [True, False, False])


def test_pickup_rows_follow_the_contact_port_order():
    compiled = compile_assembly(sealed_box_lid())
    assert compiled.port_rows == {"lid.center": 0}
    assert compiled.bank.per_event_pickup_gains.shape[0] == 1
