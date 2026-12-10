"""The bench's graph modes, expressed as rows of the resting body.

The impact plan carries one bank per body, so the table a body rests on is
not a second object at run time: its modes join the resting body's mode
list, as the legacy table family did. What changes is where the rows come
from. The table object decides which modes exist and what each one radiates;
the legacy table calibration keeps the drive and the loss, so the object
gains its frame without moving the bench's decay.

A row names the face of its dominant coordinate, so a rigid mode is labeled
after the motion it carries instead of pretending to be a bending mode.
"""
from __future__ import annotations

import math

import numpy as np

from ..modal.plate import _table_modes, _wood_axes
from .mode_row import ModeRow


def edge_loss(state) -> float:
    """The legacy bench edge-joint loss of the top's frame."""
    length, width, thickness = state.support_table.dims_m
    edge_share = min(1.0, 2.0 * thickness * (1.0 / length + 1.0 / width))
    shear_ratio = _wood_axes(state.table_mat)[1].lr
    return edge_share * math.sqrt(state.table_mat.loss_factor_eta / shear_ratio)


def _foot(state, face) -> float:
    """The tabletop footprint average of the mode a face moves."""
    if face is None or face.kind != "panel" or len(face.order) < 2:
        return 1.0
    m, n = face.order[0], face.order[1]
    dims = state.support_table.dims_m
    return float(np.prod(np.sinc(
        np.array([m * state.x, n * state.y]) / (2.0 * np.array(dims[:2])))))


_FRAME_LABELS = {"piston": "table_heave", "tilt": "table_rock"}


def _label(face) -> str:
    """The registered family name of the motion a face moves."""
    if face is None:
        return "table"
    return _FRAME_LABELS.get(face.kind, "table")


def _shape_rms(face) -> float:
    """The RMS of a mode shape over an unknown strike position.

    A bending mode's ``sin`` product averages to one half, a rigid heave is
    everywhere one, and a tilt is linear in one axis, so its square averages
    to a third. The legacy table gives every row the bending value; a rigid
    row that carries the same share would understate the motion it always
    sees.
    """
    if face is not None and face.kind == "piston":
        return 1.0
    if face is not None and face.kind == "tilt":
        return 1.0 / math.sqrt(3.0)
    return 0.5


def _orders(face) -> tuple[int, int]:
    """The bending orders a face carries, or the rigid mode's single lobe."""
    if face is None or len(face.order) < 2:
        return 1, 1
    return face.order[0], face.order[1]


def _row(state, hz: float, face, table_mass: float, scale: float,
         drive: float, loss: float) -> ModeRow:
    """One bench mode as a row of the resting body's mode list."""
    m, n = _orders(face)
    pickup = drive * _shape_rms(face) * _foot(state, face)
    return ModeRow(
        label=_label(face),
        hz=float(hz),
        pickup=np.full(len(state.points), pickup),
        mass=table_mass,
        weight=scale,
        extra_eta=loss,
        area=state.support_table.area_m2 / (4.0 * m * n),
        wavenumbers=None,
        face=face,
    )


def bench_object(state):
    """The table object behind a resting body, or None when it has no modes.

    Compiling the object and projecting it to rows are two jobs: the object is
    the table's own bank, and the rows are that bank re-referenced to the
    resting body's drive and loss. The object is cached by its spec, so both
    banks of one plan share one compile.
    """
    bench = state.support_table
    if bench is None or not any(_table_modes(state.table_mat, bench)):
        return None
    from ..graph import compile_assembly
    from ..graph.scene_table import table_scene

    spec = table_scene(material=state.table_mat.name, dims_m=bench.dims_m,
                       thickness_m=bench.dims_m[2])
    return compile_assembly(spec)


def bench_rows(state, coupling: float,
               drive: float = 1.0) -> tuple[ModeRow, ...]:
    """One row per assembled bench mode, or none when the bench has none."""
    compiled = bench_object(state)
    if compiled is None:
        return ()
    scale = math.sqrt(coupling)
    table_mass = state.support_table.mass_kg / 4.0
    loss = edge_loss(state)
    return tuple(
        _row(state, hz, face, table_mass, scale, drive, loss)
        for hz, face in zip(compiled.bank.frequency_hz, compiled.mode_faces)
    )


def bench_coupling(state) -> float:
    """The share of the strike that reaches the bench."""
    table_mass = state.support_table.mass_kg/4
    coupling = state.body_mass/(state.body_mass+table_mass)
    if state.bowl:
        # A cap transfers normal work to its base over a narrow foot ring.
        coupling *= min(1., 2*state.geom.dims_m[2]/state.geom.radius_m)
    if state.mat != state.table_mat:
        # Transmitted work across a dissimilar stock/bench interface.
        z1 = state.mat.density_kg_m3*state.mat.wave_speed_m_s
        z2 = state.table_mat.density_kg_m3*state.table_mat.wave_speed_m_s
        coupling *= 4*z1*z2/(z1+z2)**2
    return coupling


def bench_drive(state) -> float:
    """Tangential impulse a rolling sphere can transfer to the bench."""
    if state.sphere:
        return min(state.mat.mu_dynamic, 2/7)
    return 1.


def add_bench_rows(state, add) -> None:
    """Append the table object's rows to a resting body's row list."""
    for row in bench_rows(state, bench_coupling(state), bench_drive(state)):
        add(row.label, row.hz, pickup=row.pickup, inertia=row.mass,
            weight=row.weight, extra_eta=row.extra_eta, area=row.area,
            face=row.face)
