"""Uncalibrated A05 preview with a nylon A string."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.physics.cavity_modes import (
    CavityState,
    Rectangle,
    box_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston
from sensetwin.sensors.audio.pbr_engine.core.numeric import numeric
from sensetwin.sensors.audio.pbr_engine.render.compiled_model import calibrate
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


def _properties(nominal=0.0):
    inputs = (RADIUS, 1140, 2.6e9, LINE_DENSITY, TENSION_PER_RAD,
              nominal, 365, 638, 970, 0)
    result = numeric(900, (), inputs, 14)
    area, mass, ratio, axial, bending, gain, passive, tip, neck, preload = (
        result[:10].tolist()
    )
    return SimpleNamespace(
        AREA=area, NYLON=mass, RATIO=ratio, axial=axial, bending=bending,
        gain=gain, passive=passive, tip=tip, neck=neck, preload=preload,
        omega=result[10:],
    )


def __getattr__(name):
    # Keep public material constants available without loading at import.
    if name in ("AREA", "NYLON", "RATIO"):
        return getattr(_properties(), name)
    raise AttributeError(name)


def _bridge():
    # Bridge displacement per mass-normalized mode, hole moves air only.
    bridge = np.array([
        [0.05, 0.08, -0.03, 0.0],
        [1.8, -1.1, 0.9, 0.0],
        [5.0, 3.0, -2.0, 0.0],
    ])
    return BridgePort("bridge", bridge)


def _string(preload, props):
    return StringElement(
        "A", SCALE, props.NYLON, preload, props.axial, props.bending,
        decay_per_s=2.3, spans=13, relaxation_s=6e-7,
    )


def _air(props):
    top = Rectangle("wall", (0, 0, 0), (0.1, 0.1, 0))
    hole = Rectangle("aperture", (0.11, 0, 0), (0.15, 0.04, 0))
    modes = box_modes((0.25, 0.14, 0.05), 1500, [top, hole])
    # Effective neck including end corrections, mass-normalized.
    ports = np.array([[-4.0, -1.7, 1.0, -0.0],
                      [-0.0, -0.0, -0.0, props.neck]])
    return Load(CavityState(modes), ports)


def nylon(nominal_preload, *, progressive=False):
    """Scale tension with line mass to retain nominal pitch."""
    reference = FLEX if progressive else REFERENCE
    props = _properties(nominal_preload)
    graph = _graph((_string(props.preload, props),), progressive, props)
    return _build(graph, reference)


def _graph(strings, progressive, props):
    body = Body(props.omega, np.array([115., 170., 235., 105.]))
    pick = PickContact("A", 9, props.tip, 360.0, 0.14, 0.05)
    if progressive:
        pick = replace(pick, progressive_m=40e-6, damping_s_m=1.0)
    saddles = tuple(Saddle(s.name, "bridge", np.eye(3)) for s in strings)
    return InstrumentGraph(body, strings, (_bridge(),), saddles, pick,
                           (_air(props),))


def _build(graph, reference):
    compiled = compile_instrument(graph)
    cavity, = compiled.loads
    inputs = (ORIGIN, [0, 0.16, TOP], MIC, cavity.state.modes.area_m2,
              cavity.trace)
    result = numeric(901, (), np.concatenate(inputs, axis=None), 41)
    center = result[:3]
    paths = result[3:4].reshape(1, 1)
    disk = piston(result[9:], result[4], paths[:, 0])
    trace = result[5:9].reshape(1, 4)
    return Instrument(
        reference,
        _properties().gain,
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


def _compensation(model, hz):
    wire = model.driven()
    cavity, = model.cavities
    modes = cavity.state.modes
    trace = model.outward_trace
    disk, _ = calibrate(model.exterior, model.distances_m, trace)
    fit = disk.state
    inputs = (
        [SR, hz, SCALE, wire.kg_per_m, wire.bending_nm2, wire.spans],
        model.body.omega, model.body.decay_per_s, len(modes.omega),
        modes.omega, modes.area_m2, modes.pressure, cavity.trace,
        trace, fit.band_hz[[0, -1]], len(fit._w), fit._w, fit._d, fit._b,
        wire.bridge[1:],
    )
    return numeric(903, (), np.concatenate(inputs, axis=None), 1)[0]


def _opening_preload(ctx):
    angle = ctx.scene["ukulele"].data.joint_pos.torch[0, 0].item()
    props = _properties()
    inputs = (SCALE, LINE_DENSITY, TENSION_PER_RAD, ctx.target_hz,
              ctx.initial_cents, angle, getattr(ctx, "shaft_zero", 0.0),
              props.RATIO, props.NYLON)
    nominal, hz = numeric(902, (), inputs, 2)
    return _compensation(nylon(nominal, progressive=True), hz)


def settled_graph(preload_n, *, sympathetic=False):
    """Use an already compensated A preload, including the opening angle."""
    props = _properties()
    active = _string(preload_n, props)
    if sympathetic:
        passive = replace(active, name="B", kg_per_m=props.passive)
        return _graph((active, passive), True, props)
    return _graph((active,), True, props)


def settled(preload_n, *, sympathetic=False):
    graph = settled_graph(preload_n, sympathetic=sympathetic)
    return _build(graph, SYMPATHETIC if sympathetic else COMPENSATED)


def instrument(ctx):
    """Build independent loads with no stored energy for each attempt."""
    return settled(_opening_preload(ctx))


def shared_bridge(ctx):
    """Hold the passive nut fixed at the opening preload throughout."""
    return settled(_opening_preload(ctx), sympathetic=True)
