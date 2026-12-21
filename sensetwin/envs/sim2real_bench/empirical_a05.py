"""Uncalibrated A05 preview with a nylon A string."""

import math
from dataclasses import replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.physics.cavity_modes import (
    CavityState,
    Rectangle,
    box_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston
from sensetwin.sensors.audio.pbr_engine.physics.exterior_fit import (
    ExteriorState,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.instrument import (
    BridgePort,
    InstrumentGraph,
    PickContact,
    Saddle,
    StringElement,
    compile_instrument,
)

from .aud05_instrument import TOP
from .aud05_sensing import LINE_DENSITY, ORIGIN, SCALE, TENSION_PER_RAD
from .aud05_strings import Body, Instrument, Load, LossSource
from .collector_audio_scene import MIC

REFERENCE = "empirical A05 v2, uncalibrated nylon and vented wooden top"
FLEX = "empirical A05 v3, uncalibrated nylon and progressive pick"
COMPENSATED = "empirical A05 v4, uncalibrated compensated nylon preload"
SYMPATHETIC = COMPENSATED + ", shared bridge with passive B (+3% mass/m)"
RADIUS = 0.00033
AREA = math.pi * RADIUS**2
NYLON = 1140 * AREA
RATIO = NYLON / LINE_DENSITY


def _bridge():
    # Bridge displacement per mass-normalized mode, hole moves air only.
    bridge = np.array([
        [0.05, 0.08, -0.03, 0.0],
        [1.8, -1.1, 0.9, 0.0],
        [5.0, 3.0, -2.0, 0.0],
    ])
    return BridgePort("bridge", bridge)


def _string(preload):
    rigidity = 2.6e9 * AREA
    return StringElement(
        "A", SCALE, NYLON, preload, rigidity, rigidity * RADIUS**2 / 4,
        decay_per_s=2.3, spans=13, relaxation_s=6e-7,
    )


def _air():
    top = Rectangle("wall", (0, 0, 0), (0.1, 0.1, 0))
    hole = Rectangle("aperture", (0.11, 0, 0), (0.15, 0.04, 0))
    modes = box_modes((0.25, 0.14, 0.05), 1500, [top, hole])
    # Effective neck including end corrections, mass-normalized.
    neck = 1 / math.sqrt(1.2 * 0.0016 * 0.045)
    ports = np.array([[4.0, 1.7, -1.0, 0], [0, 0, 0, neck]])
    return Load(CavityState(modes), -ports)


def nylon(nominal_preload, *, progressive=False):
    """Scale tension with line mass to retain nominal pitch."""
    reference = FLEX if progressive else REFERENCE
    graph = _graph((_string(nominal_preload * RATIO),), progressive)
    return _build(graph, reference)


def _graph(strings, progressive):
    body = Body(
        2 * math.pi * np.array([365, 638, 970, 0]),
        np.array([115., 170., 235., 105.]),
    )
    pick = PickContact("A", 9, 0.001 + RADIUS, 360.0, 0.14, 0.05)
    if progressive:
        pick = replace(pick, progressive_m=40e-6, damping_s_m=1.0)
    saddles = tuple(Saddle(s.name, "bridge", np.eye(3)) for s in strings)
    return InstrumentGraph(body, strings, (_bridge(),), saddles, pick,
                           (_air(),))


def _build(graph, reference):
    center = ORIGIN + [0, 0.16, TOP]
    paths = np.array([[np.linalg.norm(center - MIC)]])
    disk = piston(
        np.linspace(150, 1500, 32), 0.1 / math.sqrt(math.pi), paths[:, 0]
    )
    compiled = compile_instrument(graph)
    cavity, = compiled.loads
    area = cavity.state.modes.area_m2
    trace = (area @ -cavity.trace / 0.01)[None, :]
    return Instrument(
        reference,
        TENSION_PER_RAD * RATIO,
        compiled.body,
        compiled.strings,
        compiled.pick,
        compiled.loads,
        disk,
        (LossSource("structural", reference, False),),
        trace,
        paths,
        direct_source_m=tuple(center), graph=graph,
    )


def _compliance(model, omega):
    body = model.body
    s = 1j * omega
    dry = body.omega**2 + s * (s + 2 * body.decay_per_s)
    cavity, = model.cavities
    modes = cavity.state.modes
    ports = modes.area_m2[:, None] * modes.pressure
    air = cavity.trace.T @ ports
    stiffness = s**2 / (s**2 + modes.omega**2)
    disk = ExteriorState(model.exterior, model.sources)
    z = disk.impedance([omega / (2 * math.pi)])[0]
    trace = model.outward_trace
    load = (air * stiffness) @ air.T + s * trace.T @ z @ trace
    bridge = model.driven().bridge[1:]
    response = bridge @ np.linalg.solve(np.diag(dry) + load, bridge.T)
    poles = np.linalg.eigvals(response)
    return poles[np.argmax(np.abs(poles))].real


def _compensation(model, hz):
    wire = model.driven()
    omega = 2 * SR * math.tan(math.pi * hz / SR)
    # Fundamental wavenumber of the fixed-end difference operator.
    k = math.pi / SCALE * np.sinc(0.5 / wire.spans)
    fixed = NYLON * (omega / k)**2 - wire.bending_nm2 * k**2
    # Effective extra speaking length is tension times compliance.
    return fixed * (1 + 2 * fixed * _compliance(model, omega) / SCALE)


def _opening_preload(ctx):
    angle = ctx.scene["ukulele"].data.joint_pos.torch[0, 0].item()
    angle -= getattr(ctx, "shaft_zero", 0.0)
    initial = ctx.target_hz * 2 ** (ctx.initial_cents / 1200)
    tension = (2 * SCALE * initial) ** 2 * LINE_DENSITY
    model = nylon(tension + angle * TENSION_PER_RAD, progressive=True)
    wire = model.driven()
    hz = math.sqrt(wire.preload_n / NYLON) / (2 * SCALE)
    return _compensation(model, hz)


def settled_graph(preload_n, *, sympathetic=False):
    """Use an already compensated A preload, including the opening angle."""
    active = _string(preload_n)
    if sympathetic:
        passive = replace(active, name="B", kg_per_m=1.03 * NYLON)
        return _graph((active, passive), True)
    return _graph((active,), True)


def settled(preload_n, *, sympathetic=False):
    graph = settled_graph(preload_n, sympathetic=sympathetic)
    return _build(graph, SYMPATHETIC if sympathetic else COMPENSATED)


def instrument(ctx):
    """Build independent loads with no stored energy for each attempt."""
    return settled(_opening_preload(ctx))


def shared_bridge(ctx):
    """Hold the passive nut fixed at the opening preload throughout."""
    return settled(_opening_preload(ctx), sympathetic=True)
