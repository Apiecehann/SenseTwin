"""Direct-impact overlap ownership and coherent tail conservation."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE, SR
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_impacts import (
    _debit_direct, _direct_audits_many,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    OwnerMap,
)

_SCALE = 4.0 * np.pi / (AIR_IMPEDANCE * SR)


class _Renderer:
    def _add_radiation(self, audio, source, contact, start, normal=None):
        audio[start:start + len(source)] += source


def _item(owner, onset, source):
    contact = SimpleNamespace(time_s=onset / SR, measured_load=None)
    endpoint = SimpleNamespace(port_b=f"{owner}.element.p")
    endpoint.collision_id = "shared"
    event = SimpleNamespace(contact=endpoint)
    plan = SimpleNamespace(punch_mass_kg=0.0)
    radiation = SimpleNamespace(event_index=0, contact=contact,
                                sources=(source,))
    return SimpleNamespace(
        direct=True, radiation=(plan, (radiation,)),
        plan=SimpleNamespace(events=(event,)),
        impact=SimpleNamespace(contacts=(contact,)))


def _owners():
    owners = OwnerMap(())
    owners.register(("A",))
    owners.register(("B",))
    return owners


def test_direct_audit_combines_overlapping_waveforms_once():
    items = (_item("A", 0, np.array([1., 1., 0.])),
             _item("A", 1, np.array([1., 1.])))
    rows = _direct_audits_many(_Renderer(), items, 4, _owners())
    assert len(rows) == 1
    assert rows[0][1] == ((0, 0), (1, 0))
    assert rows[0][2] == "A"
    assert rows[0][3].samples == 3
    assert rows[0][4] == pytest.approx(6.0 * _SCALE)
    assert rows[0][3].input_work == rows[0][3].radiated


def test_nonradiating_contact_does_not_split_an_earlier_tail():
    items = [_item("A", 0, np.array([1., 1., 0.])),
             _item("A", 1, np.array([1., 1.]))]
    quiet = _item("A", 3, np.array([1.0]))
    quiet.direct = False
    quiet.radiation = None
    items.append(quiet)
    rows = _direct_audits_many(_Renderer(), items, 4, _owners())
    assert len(rows) == 1
    assert rows[0][4] == pytest.approx(6.0 * _SCALE)
    assert rows[0][3].samples == 3


def test_same_owner_overlapping_tail_is_conserved_once():
    items = (_item("A", 0, np.ones(100)),
             _item("A", 10, np.ones(1)))
    rows = _direct_audits_many(_Renderer(), items, 100, _owners())
    assert len(rows) == 1
    assert rows[0][1] == ((0, 0), (1, 0))
    assert rows[0][2] == "A"
    assert rows[0][3].samples == 100
    assert rows[0][4] == pytest.approx(103.0 * _SCALE)


def test_driven_event_span_includes_longer_ordinary_source():
    from sensetwin.sensors.audio.pbr_engine.render import (
        modal_energy_impact_direct as direct,
    )
    item = _item("A", 0, np.ones(20000))
    contact = item.impact.contacts[0]
    contact.measured_load = (1.0, 0.001, 1.0)
    contact.law = SimpleNamespace(tau_c_s=0.0)
    item.radiation[1][0].force = np.ones(1)
    bank = SimpleNamespace(rt60_s=np.array([0.2]))
    with patch.object(direct, "_driven_info",
                      return_value=(contact, bank, 0.001)):
        spans = direct._direct_event_spans((item,), 100000)
    assert spans[0][1] == 20000


def test_mixed_owner_overlap_uses_separate_self_energies():
    items = (_item("A", 0, np.ones(100)),
             _item("B", 10, np.ones(1)))
    rows = _direct_audits_many(_Renderer(), items, 100, _owners())
    assert len(rows) == 2
    by_owner = {row[2]: row for row in rows}
    assert by_owner["A"][1] == ((0, 0),)
    assert by_owner["B"][1] == ((1, 0),)
    assert by_owner["A"][4] == pytest.approx(100.0 * _SCALE)
    assert by_owner["B"][4] == pytest.approx(1.0 * _SCALE)
    assert all(row[3].samples == 100 for row in rows)
    assert all(row[3].input_work == row[3].radiated for row in rows)
    clusters = [(((0, 0), (1, 0)), 0, 100)]
    debits = [{}]
    for row in rows:
        _debit_direct(row, clusters, debits)
    assert debits[0]["A"] == pytest.approx(100.0 * _SCALE)
    assert debits[0]["B"] == pytest.approx(1.0 * _SCALE)
