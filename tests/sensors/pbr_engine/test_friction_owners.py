"""Joint-work and pressure checks for prepared friction banks."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_friction_gains_batch import _posed_bank
from test_friction_render import _bank, native_lib
from sensetwin.sensors.audio.pbr_engine.render import friction_batch as batch
from sensetwin.sensors.audio.pbr_engine.render.friction_bank import (
    FrictionBankPlan,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_owners import (
    bank_plans, source_world,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import _native_modes
from sensetwin.sensors.audio.pbr_engine.render.shared_work import (
    BankInput, Drive, measure_shared,
)


COUNT = 48
INITIAL = np.array([[1.e-7], [0.001]])


def _item(amount, **kwargs):
    drive = np.full((1, COUNT), float(amount))
    return FrictionBankPlan("g", _bank(), drive, members=("a",), **kwargs)


def _prepared(items):
    return SimpleNamespace(n_samples=COUNT, sources=tuple(
        SimpleNamespace(banks=(item,)) for item in items))


def _render(native, items, opening):
    renderer = SimpleNamespace(native_batch=native, modal_state=opening)
    audio = np.zeros(COUNT)
    batch.render_prepared(renderer, _prepared(items), audio)
    return audio, renderer.modal_state


def _measure(native, items):
    bank = items[0].bank
    tag = (0, "g")
    entry = BankInput(_native_modes(bank), bank.radiation_resistance, INITIAL)
    drives = {}
    for i, item in enumerate(items):
        force = np.zeros_like(item.drive)
        force[:, item.start:] = item.drive[:, :COUNT - item.start]
        drives[0, (i, i + 10)] = Drive(np.zeros_like(force), force)
    result = measure_shared(native, {tag: entry}, {tag: drives},
                            samples=COUNT, sample_rate=48000)
    motion = result.terminal[tag]
    energy = .5 * (motion[1, 0]**2 + (2000 * np.pi * motion[0, 0])**2)
    assert energy == pytest.approx(result.banks[0][1].stored_j, abs=1.e-18)
    return motion


@pytest.mark.parametrize("drives", [
    (1, 1), (1, -1), (0, 0), tuple(range(8)), tuple(range(9)),
])
def test_joint_work_terminal_and_pressure(native_lib, drives):
    native = NativeBatch(native_lib)
    items = tuple(map(_item, drives))
    key = batch._bank_key(items[0])
    opening = {key: INITIAL}
    expected = _measure(native, items)
    reference, _ = _render(native, [_item(sum(drives))], opening)
    assert np.any(reference)
    for order in (items, reversed(items)):
        audio, state = _render(native, order, opening)
        np.testing.assert_array_equal(audio, reference)
        np.testing.assert_array_equal(state[key], expected)


def test_offset_overlap_and_late_drive(native_lib):
    native = NativeBatch(native_lib)
    items = (_item(1, start=8), _item(-2, start=12))
    key = batch._bank_key(items[0])
    _, state = _render(native, items, {key: INITIAL})
    np.testing.assert_array_equal(state[key], _measure(native, items))


def test_world_and_disjoint_members_survive_replacement(native_lib):
    native = NativeBatch(native_lib)
    a = _item(1)
    b = replace(a, members=("b",))
    c = _item(3, world=1)
    _, state = _render(native, [a, b, c], {})
    assert len(state) == 3
    assert sorted([*state, ("g", ("a",))])[0] == ("g", ("a",))
    changed = replace(a, bank=replace(a.bank, frequency_hz=np.array([500.])))
    _, new = _render(native, [changed], state)
    assert set(new) == set(map(batch._bank_key, (b, c, changed)))
    for item in (b, c):
        key = batch._bank_key(item)
        np.testing.assert_array_equal(new[key], state[key])


def test_binding_world_must_be_unique():
    source = SimpleNamespace(source_id="a", segment_id="b")
    row = SimpleNamespace(**vars(source), world=2)
    binding = SimpleNamespace(rows=[row])
    obs = SimpleNamespace(point_bindings=[binding])
    assert source_world(obs, source) == 2
    binding.rows.append(SimpleNamespace(**vars(source), world=1))
    with pytest.raises(batch.FrictionRenderError, match="world"):
        source_world(obs, source)


def test_poses_and_basis_must_agree():
    item = replace(_item(1), bank=_posed_bank(COUNT))
    mismatch = replace(item, start=1)
    with pytest.raises(batch.FrictionRenderError, match="poses"):
        list(bank_plans(_prepared((item, mismatch))))
    source = item.bank.radiation_source
    base = replace(source.base, blocks=(-source.base.blocks[0],))
    bank = replace(item.bank, radiation_source=replace(source, base=base))
    mismatch = replace(item, bank=bank)
    with pytest.raises(batch.FrictionRenderError, match="basis"):
        list(bank_plans(_prepared((item, mismatch))))


def test_legacy_pairs_do_not_claim_joint_membership():
    from sensetwin.sensors.audio.pbr_engine.render.point_trial import _assign

    a = replace(_item(1), members=("a", "b"))
    b = replace(_item(1), members=("b", "c"))
    assert len(list(bank_plans(_prepared((a, b))))) == 2
    members = {}
    _assign(0, a.members, members, "first", a.bank)
    with pytest.raises(ValueError, match="ambiguous physical bank"):
        _assign(0, b.members, members, "second", b.bank)
