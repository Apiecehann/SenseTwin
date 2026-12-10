"""The body mode stage: scene dispatch, family calibration and bench rows."""
from __future__ import annotations

from dataclasses import replace

from ...core.flow import StageFinished
from ..bodies import _body_material
from ..modal.plate import _wood_axes
from ..modal.rail import _rail_resonator, _wall_resonator
from .bench_modes import add_bench_rows
from .body_modes import ROW_BUILDERS, _mode_adder
from .graph_source import (
    encloses_air,
    matched_rule,
    plate_contact,
    scene_assembly,
    scene_records,
    split_label,
    transit_band,
)
from .scene_rows import relabel, select


def _stage_body_modes(state):
    """Resolve body mode frequencies and modal mass."""
    add = _mode_adder(state)
    rule = matched_rule(state)
    _prepare(state, rule)
    records = scene_records(state)
    if records is None:
        _legacy_modes(state, add)
    else:
        _scene_modes(state, add, rule, records)
    _add_bench(state, add, rule)
    state.modes.sort(key=lambda row: row.hz)
    state.labels = tuple(row.label for row in state.modes)


def _prepare(state, rule):
    """Resolve the family facts a scene and its calibration share."""
    _, state.shear_axes = _wood_axes(state.mat)
    state.floor_area = state.radiation_area
    state.table_mat = (
        _body_material(state.support_table)
        if state.support_table is not None else None
    )
    state.rule_name = rule.name
    state.porous = rule.name == "porous"
    state.backed_rubber = rule.name == "backed_rubber"
    state.bowl = rule.name == "thin_bowl_shell"
    state.sphere = rule.name == "solid_sphere"
    state.shell_section = rule.shell_section
    state.wall_base_foot = rule.wall_base_foot
    state.transit_band = transit_band(state.geom)
    compiled = scene_assembly(state)
    state.enclosed = compiled is not None and encloses_air(compiled)


def _scene_modes(state, add, rule, records):
    """Rows from the scene's mode set, calibrated by the family."""
    if rule.whole_bank:
        raise StageFinished(_scene_bank(state))
    candidates = []
    ROW_BUILDERS[rule.name](state, _mode_adder(state, candidates))
    state.modes.extend(select(candidates, records, rule.name, state))


def _scene_bank(state):
    """The compiled scene bank with its coordinate labels made plain."""
    compiled = scene_assembly(state)
    return replace(compiled.bank, labels=tuple(
        relabel(state.rule_name, split_label(name)[1])
        for name in compiled.bank.labels
    ), encloses_air=state.enclosed,
        mass_normalized_drives=plate_contact(compiled))


def _legacy_modes(state, add):
    """The family's own mode enumeration, until its bucket moves."""
    if state.rule_name == "rail_supported":
        raise StageFinished(_rail_bank(state))
    if state.rule_name == "fixed_wall":
        raise StageFinished(_wall_bank(state))
    ROW_BUILDERS[state.rule_name](state, add)


def _rail_bank(state):
    return _rail_resonator(
        state.mat, state.geom, state.points, state.support_table,
        state.contact_load, state.strike_radii,
        structural_damping_scale=state.structural_damping_scale,
    )


def _wall_bank(state):
    return _wall_resonator(
        state.mat, state.geom, state.points, state.support_table,
        state.structural_damping_scale,
    )


def _add_bench(state, add, rule):
    """The table object's rows, for a family that borrows them."""
    if (state.support_table
            and state.geom.support_boundary == "table_resting"
            and rule.bench_coupled
            and not state.backed_rubber):
        add_bench_rows(state, add)
