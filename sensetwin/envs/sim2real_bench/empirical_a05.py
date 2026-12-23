"""A05 physical graph with a common, vented soundbox."""

from dataclasses import replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    PhysicalGraph, compile_physical,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.instrument import (
    InstrumentGraph, PickContact, Saddle,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.physical import (
    AcousticLoad, Interaction,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.soundbox import (
    equilibrium,
)

from .aud05_graph import radiator, reference_soundbox as soundbox
from .aud05_law import RADIUS, TENSION_PER_RAD, active, opening
from .aud05_sensing import node_frame
from .aud05_strings import Instrument, LossSource
from .collector_audio_scene import MIC

REFERENCE = "empirical A05 v5, uncalibrated vented soundbox"
SYMPATHETIC = REFERENCE + ", shared bridge with passive B (+3% mass/m)"


def _strings(preload_n, sympathetic):
    wire = active(preload_n)
    if sympathetic:
        passive = replace(wire, name="B", kg_per_m=1.03 * wire.kg_per_m)
        return wire, passive
    return (wire,)


def settled_graph(preload_n, *, sympathetic=False):
    """A single pick and one cavity even in the passive string test."""
    box = soundbox()
    strings = _strings(preload_n, sympathetic)
    _, frame = node_frame(1.)
    saddles = tuple(Saddle(s.name, "bridge", frame) for s in strings)
    pick = PickContact("A", 9, .001 + RADIUS, 360., .14, .05, 40e-6, 1.)
    return PhysicalGraph(
        bodies=(box.modal,), strings=strings, saddles=saddles,
        picks=(Interaction("blade", pick),),
        loads=(AcousticLoad("cavity", box.modal.id, box.load()),),
    )


def _exterior(load):
    center, radius = radiator()
    distance = np.linalg.norm(center - MIC)
    disk = piston(np.linspace(150., 1500., 32), radius, [distance])
    inward = load.state.modes.area_m2 @ load.trace
    trace = -inward[None, :] / disk.area_m2[0]
    return disk, trace, np.array([[distance]]), tuple(center)


def settled(preload_n, *, sympathetic=False):
    graph = settled_graph(preload_n, sympathetic=sympathetic)
    reference = SYMPATHETIC if sympathetic else REFERENCE
    model = compile_physical(graph).instrument
    state = equilibrium(model, graph.saddles[0].frame)
    load, = model.loads
    disk, trace, paths, center = _exterior(load)
    evidence = InstrumentGraph(
        model.body, graph.strings, graph.bodies[0].ports, graph.saddles,
        graph.picks[0].pick, model.loads,
    )
    return Instrument(
        reference, TENSION_PER_RAD, model.body, model.strings, model.pick,
        model.loads, disk, (LossSource("structural", reference, False),),
        trace, paths, direct_source_m=center, graph=evidence,
        equilibrium=state,
    )


def instrument(ctx):
    return settled(opening(ctx))


def shared_bridge(ctx):
    """Hold the passive nut fixed at the opening preload throughout."""
    return settled(opening(ctx), sympathetic=True)
