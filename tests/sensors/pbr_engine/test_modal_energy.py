"""Python contracts for object-owned forced modal energy ledgers."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import json

import numpy as np
import pytest

from test_friction_render import (
    _bank, _observation, _prepare, _renderer, _source,
)
from test_native_parity import native_lib  # noqa: F401
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.render import modal_energy
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyAudit, ModalEnergyError, _metadata, audit_bank,
    audit_bank_checkpoints, empty_audit,
)
from sensetwin.sensors.audio.pbr_engine.render import modal_energy_objects
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    OwnerMap, _fit_source, _source_audit, grouped_bank_drives,
    prepare_energy_sources, source_key,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_prepared import (
    FrictionBankPlan, FrictionSourcePlan,
)


def _source_item(bank, drive, power):
    plan = FrictionBankPlan("A", bank, drive, members=("A",),
                            identity=object())
    return FrictionSourcePlan(None, (plan,), np.zeros(3), power, 0, "A")


def test_offset_audit_keeps_the_complete_decay_tail(native_lib):
    bank = _bank()
    drive = np.array([[0.01] * 20 + [0.0] * 80])
    renderer = _renderer(native_lib)
    audit = audit_bank(renderer, bank, drive)
    local = audit_bank(renderer, bank, drive[:, :20])
    assert audit.samples == 20 + modal_energy.decay_tail_samples(bank)
    assert audit.vibration == pytest.approx(local.vibration, rel=1.e-12)
    assert audit.input_work == pytest.approx(local.input_work, rel=1.e-12)
    assert audit.radiated == pytest.approx(local.radiated, rel=1.e-12)
    assert audit.loss == pytest.approx(local.loss, rel=1.e-12)


def test_signed_port_work_can_decrease_without_clipping(native_lib):
    bank = _bank()
    drive = np.zeros((1, 400))
    drive[0, :100] = 0.01
    drive[0, 100:200] = -0.1
    drive[0, 200:300] = 0.1
    renderer = _renderer(native_lib)
    audit, work = audit_bank_checkpoints(
        renderer, bank, drive, (0, 200, 250))
    assert work[2] < work[1]
    assert work[0] == 0.0
    assert audit.max_residual < 1.0e-12


def test_native_binding_rejects_bad_shapes_before_export(native_lib):
    renderer = _renderer(native_lib)
    with pytest.raises(ModalEnergyError, match="rows"):
        audit_bank(renderer, _bank(), np.ones((2, 4)))
    bad = SimpleNamespace(**(vars(_bank()) | {
        "radiation_resistance": np.ones(2)}))
    with pytest.raises(ModalEnergyError, match="resistance"):
        audit_bank(renderer, bad, np.ones((1, 4)))
    with pytest.raises(ModalEnergyError, match="nonnegative"):
        audit_bank(renderer, _bank(), np.ones((1, 4)), np.full(4, -1.0))


def test_checkpoint_samples_are_validated(native_lib):
    renderer = _renderer(native_lib)
    for points in ((-1,), (5,), (2, 1), (1.5,)):
        with pytest.raises(ModalEnergyError, match="checkpoint"):
            audit_bank_checkpoints(renderer, _bank(), np.ones((1, 4)),
                                   points)


def test_zero_power_nonzero_traction_scales_the_source_to_zero(native_lib):
    prepared = _prepare(_renderer(native_lib),
                        _observation((_source(force=3.0, power=0.0),)))
    source = prepared.sources[0]
    assert source.scale == 0.0
    assert np.all(source.banks[0].drive == 0.0)
    key = source_key(prepared.sources[0])
    assert prepared.meta["source_energy"][key]["input_work_j"] == 0.0
    json.dumps(prepared.meta)


def test_object_ledger_reuses_audits(native_lib):
    renderer = _renderer(native_lib)
    one = _prepare(renderer, _observation((_source(force=1.e6, power=1.e-6),)))
    with patch.object(modal_energy_objects, "_source_audits",
                      wraps=modal_energy_objects._source_audits) as spy:
        two = _prepare(renderer, _observation((
            _source("a", force=1.e6, power=1.e-6),
            _source("b", force=1.e6, power=1.e-6))))
    assert spy.call_count == 1
    assert all(item.scale < 1.0 for item in two.sources)
    assert all(two.meta["source_energy"][source_key(item)]["scale"] ==
               item.scale for item in two.sources)
    assert two.sources[0].scale == one.sources[0].scale
    source_work = sum(item["input_work_j"]
                      for item in two.meta["source_energy"].values())
    object_work = sum(item["input_work_j"]
                      for item in two.meta["modal_energy"].values())
    assert object_work >= source_work * (1.0 - 1.0e-12)


def test_fit_scale_reduces_energy_and_ratio_together():
    item = _source_item(_bank(), np.zeros((1, 0)), np.zeros(0))
    audit = ModalEnergyAudit(input_work=4.0, max_work_ratio=4.0)
    with patch.object(modal_energy_objects, "_source_audit",
                      return_value=audit):
        fitted, total = _fit_source(None, item)
    assert fitted.scale == 0.5
    assert total.input_work == 1.0
    assert total.max_work_ratio == 1.0


def test_signed_work_overshoot_uses_native_max_ratio(native_lib):
    renderer = _renderer(native_lib)
    bank = _bank()
    drive = np.zeros((1, 400))
    drive[0, :100] = 0.1
    drive[0, 100:200] = -0.1
    peak = audit_bank(renderer, bank, drive).max_work
    power = np.full(400, 0.25 * peak * SR / 400)
    total = _source_audit(renderer, _source_item(bank, drive, power))
    assert total.max_work_ratio > 1.0
    assert total.input_work < float(np.sum(power)) / SR


def test_zero_power_excursion_then_funded_work_scales_to_zero(native_lib):
    renderer = _renderer(native_lib)
    bank = _bank()
    drive = np.zeros((1, 400))
    drive[0, :100] = 0.1
    drive[0, 100:200] = -0.1
    drive[0, 300:400] = 0.1
    power = np.zeros(400)
    power[200:] = 1.0
    fitted, total = _fit_source(renderer, _source_item(bank, drive, power))
    assert fitted.scale == 0.0
    assert np.all(fitted.banks[0].drive == 0.0)
    assert total.input_work == 0.0


def test_two_active_low_work_banks_do_not_duplicate_baseline_ratio(native_lib):
    renderer = _renderer(native_lib)
    item = _source_item(_bank(), np.full((1, 4), 0.001), np.full(4, 1.e6))
    first = item.banks[0]
    second = replace(first, identity=object())
    item = replace(item, banks=(first, second))
    fitted, total = _fit_source(renderer, item)
    assert fitted.scale == 1.0
    assert total.max_work_ratio == 1.0


def test_nonzero_source_start_uses_local_allowance(native_lib):
    renderer = _renderer(native_lib)
    item = _source_item(_bank(), np.ones((1, 4)), np.full(4, 1.e6))
    plan = replace(item.banks[0], start=960)
    item = replace(item, banks=(plan,), start=960)
    total = _source_audit(renderer, item)
    assert total.samples > 0
    assert total.max_work_ratio == 1.0


def test_merged_owner_balance_includes_direct_and_multiple_banks():
    first = ModalEnergyAudit(vibration=1.0, input_work=3.0, radiated=1.0,
                             loss=1.0, samples=2)
    direct = ModalEnergyAudit(input_work=2.0, radiated=2.0, samples=1)
    metadata = _metadata({"A": first + direct}, {})
    assert metadata["modal_energy"]["A"]["input_work_j"] == 5.0
    with pytest.raises(ModalEnergyError, match="balance"):
        _metadata({"A": first + replace(direct, radiated=3.0)}, {})


def test_summary_rejects_negative_physical_energy():
    from sensetwin.sensors.audio.pbr_engine.render.modal_energy_native import (
        _summary_audit,
    )
    values = np.zeros(10)
    values[2] = -1.0
    with pytest.raises(ModalEnergyError, match="negative energy"):
        _summary_audit(values, 1)


def test_empty_sources_return_empty_scalar_metadata(native_lib):
    sources, metadata = prepare_energy_sources(_renderer(native_lib), (), 10)
    assert sources == ()
    assert metadata == {"modal_energy": {}, "source_energy": {}}


def test_stable_ledger_identity_is_separate_from_render_owner():
    first = SimpleNamespace(banks=(SimpleNamespace(
        owner="AB", members=("A", "B")),))
    second = SimpleNamespace(banks=(SimpleNamespace(
        owner="AC", members=("A", "C")),))
    owners = OwnerMap((first, second))
    assert owners.stable_label(("A",)) == "A|B|C"
    assert owners.stable_label(("B",)) == "A|B|C"
    assert owners.current_label(("A",)) == "A"
    assert owners.current_label(("B",)) == "B"
    assert owners.label(("A",)) == "A|B|C"


def test_bank_identity_keeps_old_and_new_compiled_banks_separate():
    bank = _bank()
    first = SimpleNamespace(banks=(SimpleNamespace(
        owner="A", members=("A",), identity=object(), bank=bank,
        drive=np.ones((1, 4)), start=0),))
    second = SimpleNamespace(banks=(SimpleNamespace(
        owner="A", members=("A",), identity=object(), bank=bank,
        drive=np.ones((1, 4)), start=0),))
    groups = grouped_bank_drives((first, second), OwnerMap((first, second)))
    assert len(groups) == 2


def test_bank_key_ignores_pose_tracks_for_mechanical_aggregation():
    bank = _bank()
    identity = object()
    first_bank = replace(bank, radiation_source=SimpleNamespace(
        poses=(np.zeros((2, 7)),)))
    second_bank = replace(bank, radiation_source=SimpleNamespace(
        poses=(np.ones((2, 7)),)))
    first = SimpleNamespace(banks=(SimpleNamespace(
        owner="A", members=("A",), identity=identity, bank=first_bank,
        drive=np.ones((1, 4)), start=0),))
    second = SimpleNamespace(banks=(SimpleNamespace(
        owner="A", members=("A",), identity=identity, bank=second_bank,
        drive=np.ones((1, 4)), start=0),))
    groups = grouped_bank_drives((first, second), OwnerMap((first, second)))
    assert len(groups) == 1
    segments = next(iter(groups.values()))[2]
    assert len(segments) == 2


def test_equivalent_bank_object_audit_uses_summed_clip_drives(native_lib):
    renderer = _renderer(native_lib)
    prepared = _prepare(renderer, _observation((_source("a"), _source("b"))))
    item = prepared.sources[0]
    bank_plan = item.banks[0]
    summed = bank_plan.drive + prepared.sources[1].banks[0].drive
    expected = audit_bank(renderer, bank_plan.bank, summed)
    actual = prepared.meta["modal_energy"]["A"]
    assert actual["input_work_j"] == pytest.approx(
        expected.metadata()["input_work_j"], rel=1.0e-12)
    assert actual["radiated_energy_j"] == pytest.approx(
        expected.metadata()["radiated_energy_j"], rel=1.0e-12)


def test_audit_addition_rejects_nonfinite_values():
    audit = empty_audit()
    bad = replace(audit, input_work=np.nan)
    with pytest.raises(ModalEnergyError, match="finite"):
        audit + bad
