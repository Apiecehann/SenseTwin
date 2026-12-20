"""Debit generated strikes against motion under all applied loads."""
from dataclasses import replace

import numpy as np

from .angular_budget import signed_work


def generated_clusters(groups, records, direct, n_samples):
    from .modal_energy_impacts import _require_physical_clusters

    internal = [_internal(record) for record in records]
    if all(r.valid == i.valid for r, i in zip(records, internal)):
        return _require_physical_clusters(records, direct, n_samples)
    _set_work(groups, records, internal)
    debits = tuple(row for row in direct if _generated(row[1], internal))
    return _require_physical_clusters(internal, debits, n_samples)


def _set_work(groups, records, internal):
    work = {}
    for owner, bank, segments in groups:
        _attribute(work.setdefault(owner, {}), bank, segments, records,
                   internal)
    for row in internal:
        row.work = work


def _internal(record):
    contacts = record.prepared.impact.contacts
    valid = {i: value for i, value in record.valid.items()
             if getattr(contacts[i], "measured_load", None) is None}
    return replace(record, valid=valid)


def _generated(entries, internal):
    return all(event in internal[index].valid for index, event in entries)


def _attribute(values, bank, segments, records, internal):
    from .modal_energy_impacts import _group_spec, _checkpoint_start

    selected = [(i, {k: v for k, v in spans.items()
                     if k in internal[i].valid}) for i, spans in segments]
    selected = [(i, spans) for i, spans in selected if spans]
    if not selected:
        return
    start = _checkpoint_start(segments)
    offset = _checkpoint_start(selected) - start
    _, full, _, _, points = _group_spec(bank, segments, records)
    _, part, _, _, _ = _group_spec(bank, selected, records)
    component = np.zeros_like(full)
    component[:, offset:offset + part.shape[1]] = part
    work = np.r_[0., np.cumsum(signed_work(bank, full, component))]
    for point in points:
        time = point + start
        values[time] = values.get(time, 0.) + float(work[point])
