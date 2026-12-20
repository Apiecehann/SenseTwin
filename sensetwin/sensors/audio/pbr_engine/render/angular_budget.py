"""Apply generated angular textures alongside prescribed traction."""
from dataclasses import replace

import numpy as np

from ..core.constants import SR
from .modal_energy import ModalEnergyError


def combine(renderer, items):
    """Preserve measured traction while fitting generated components."""
    if not any(item.generated for item in items):
        return items
    from .modal_energy_objects import _fit_source

    angular = tuple(tuple(_fit_source(renderer, row)[0]
                          for row in item.generated) for item in items)
    return _balance(items, angular)


def _balance(items, angular):
    for _ in range(64):
        mixed = tuple(_mixed(item, rows) for item, rows in zip(items, angular))
        tracks = _trajectories(mixed)
        invalid = _invalid(angular, tracks)
        if not invalid:
            return mixed
        angular = _reduce_invalid(angular, invalid)
    raise ModalEnergyError("Generated angular excitation exceeds allowance")


def _invalid(angular, tracks):
    return {id(row) for rows in angular for row in rows
            if not _valid(row, tracks)}


def _reduce_invalid(angular, invalid):
    return tuple(tuple(_reduce(row) if id(row) in invalid else row
                       for row in rows) for rows in angular)


def _mixed(item, rows):
    if not rows:
        return item
    return replace(item, banks=_sum_banks(item, rows), generated=())


def _trajectories(items):
    from .modal_energy_objects import OwnerMap, grouped_bank_drives
    from .modal_energy_objects import _segment_drive

    groups = grouped_bank_drives(items, OwnerMap(items))
    return {key: (min(t for t, _ in parts), _segment_drive(bank, parts))
            for (_, key), (_, bank, parts) in groups.items()}


def shared_work(items):
    """Attribute each load's work on its actual bank trajectory."""
    from .modal_energy_objects import source_key

    if len(items) < 2:
        return {}
    tracks = _trajectories(items)
    return {source_key(item): float(np.sum(_work(item, tracks)))
            for item in items}


def _reduce(row):
    banks = tuple(replace(b, drive=b.drive * .5) for b in row.banks)
    return replace(row, banks=banks, scale=row.scale * .5)


def _sum_banks(item, angular):
    return tuple(_sum_bank(rows) for rows in zip(
        item.banks, *(row.banks for row in angular), strict=True))


def _sum_bank(rows):
    width = max(b.drive.shape[1] for b in rows)
    drive = np.zeros((len(rows[0].bank.mass_kg), width))
    for bank in rows:
        drive[:, :bank.drive.shape[1]] += bank.drive
    return replace(rows[0], drive=drive)


def _valid(row, tracks):
    work = _work(row, tracks)
    return np.all(np.cumsum(work) <= np.cumsum(row.power_w) / SR)


def _work(row, tracks):
    from .modal_energy_objects import bank_key

    work = np.zeros_like(row.power_w)
    for component in row.banks:
        start, drive = tracks[bank_key(component)]
        offset = component.start - start
        width = component.drive.shape[1]
        local = np.pad(component.drive, ((0, 0), (offset, 0)))
        work[:width] += signed_work(component.bank, drive, local)[offset:]
    return work


def signed_work(bank, drive, component):
    """Exact ZOH displacement increments on the combined modal trajectory."""
    work = np.zeros(component.shape[1])
    for i, mass in enumerate(bank.mass_kg):
        if np.any(component[i]):
            delta = _increments(bank, i, drive[i, :len(work)])
            work += mass * component[i] * delta
    return work


def _increments(bank, i, acceleration):
    from scipy.linalg import expm
    from scipy.signal import lfilter

    w = 2 * np.pi * bank.frequency_hz[i]
    decay = np.log(1000.) / bank.rt60_s[i]
    matrix = expm(np.array([[0., 1., 0.], [-w*w, -2*decay, 1.],
                            [0., 0., 0.]]) / SR)
    a, b, q = matrix[0]
    c, d, v = matrix[1]
    position = lfilter([q, b*v - d*q], [1., -a-d, a*d-b*c], acceleration)
    return np.diff(position, prepend=0.)
