"""A finite rim support changes the pressure of a struck plate."""
from __future__ import annotations

import numpy as np

from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.core.contact_record import ContactRecord
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    JunctionSpec,
    PortSpec,
)


def _scene(stiffness):
    plate = ElementSpec(
        "panel", "plate", "hardwood", (.40, .30, .004),
        thickness_m=.004, max_modes=4,
        ports=(
            PortSpec("middle", "point"),
            PortSpec("rim", "point", position=(.20, .03, 0.0),
                     footprint_radius_m=.02),
        ),
    )
    support = JunctionSpec("foot", "support", ("panel.rim",),
                           stiffness_n_m=stiffness)
    return AssemblySpec((plate,), (support,),
                        contact_ports=("panel.middle",))


def _observation(spec):
    contact = ContactRecord(time_s=.005, port_b="panel.middle",
                            normal=(0.0, 0.0, -1.0))
    return CausalSceneObservation(
        mechanism_kind="assembly_impact", duration_s=.1,
        n_samples=int(.1 * SR), seed=0, primary_material="hardwood",
        mass_kg=.05, assembly_spec=spec,
        events=[DiscreteStrikeEvent(
            .005, .01, 1.0, .0003, contact=contact,
        )],
    )


def test_a_rim_support_changes_the_rendered_pressure():
    renderer = make_renderer()
    soft = renderer.render_stream_window(_observation(_scene(1.0e3)))[0]
    stiff = renderer.render_stream_window(_observation(_scene(1.0e8)))[0]
    assert np.all(np.isfinite(soft)) and np.all(np.isfinite(stiff))
    assert np.max(np.abs(soft)) > 0.0 and np.max(np.abs(stiff)) > 0.0
    assert not np.allclose(soft, stiff, rtol=1.0e-3, atol=1.0e-9)
