"""Apply generated angular textures alongside prescribed traction."""
from bisect import bisect_right
from dataclasses import replace

import numpy as np

from ..core.constants import SR
from ..physics.modal_forced_coefficients import _zoh, forced_coefficients
from .modal_energy import check_generated_work


def combine(items):
    """Superpose each raw texture once, at the prescribed load's gain."""
    return tuple(_mixed(item, item.generated) for item in items)


def source_reports(items, work, span):
    """Distinguish signed work from each texture's finite energy supply."""
    from .modal_energy_objects import source_key

    return {source_key(item): _report(item, work, span) for item in items}


def _report(item, work, span):
    base = _component(item, work, span)
    textures = tuple(_component(row, work, span) for row in item.generated)
    total = base["input_work_j"] + sum(t["input_work_j"] for t in textures)
    return {**base, "scale": item.scale, "input_work_j": total,
            "traction_work_j": base["input_work_j"], "textures": textures}


def _component(item, work, span):
    first = max(0, span[0] - item.start)
    stop = max(first, span[1] - item.start)
    signed = work[id(item)][first:stop]
    report = {"input_work_j": float(np.sum(signed)),
              "mechanism": item.mechanism}
    if not item.prescribed:
        power = np.asarray(item.power_w, dtype=float)[first:stop]
        report.update(_check_work(power, signed))
    return report


def _check_work(power, signed):
    check_generated_work(signed, power, SR,
                         "Generated friction exceeds its work allowance")
    return {"available_j": float(np.sum(power) / SR)}


def _mixed(item, rows):
    if not rows:
        return item
    return replace(item, banks=_sum_banks(item, rows), generated=())


def _trajectories(items):
    from .modal_energy_objects import OwnerMap, grouped_bank_drives
    groups = grouped_bank_drives(items, OwnerMap(items))
    return {key: _track(bank, parts)
            for (_, key), (_, bank, parts) in groups.items()}


def _windows(parts):
    from .modal_energy_batch import _starts_group

    # Keep even zero net input during opposing measured and generated loads.
    group = []
    end = -1
    for start, drive in sorted(parts, key=lambda part: part[0]):
        if _starts_group(group, start, end):
            yield group
            group = []
        group.append((start, drive))
        end = max(end, start + drive.shape[1])
    yield group


def _track(bank, parts):
    from .modal_energy_objects import _segment_drive

    steps = _steps(bank)
    state = np.zeros((len(steps), 2))
    starts, deltas = [], []
    end = None
    for group in _windows(parts):
        start = group[0][0]
        drive = _segment_drive(bank, group)
        gap = start - end if end is not None else 0
        starts.append(start)
        deltas.append(_advance(steps, state, gap, drive))
        end = start + drive.shape[1]
    return starts, deltas


def shared_work(items):
    """Attribute each load's work on its actual bank trajectory."""
    from .modal_energy_objects import source_key

    if len(items) < 2:
        return {}
    tracks = _trajectories(items)
    return {source_key(item): float(np.sum(_work(item, tracks)))
            for item in items}


def _sum_banks(item, angular):
    return tuple(_sum_bank(rows) for rows in zip(
        item.banks, *(row.banks for row in angular), strict=True))


def _sum_bank(rows):
    width = max(b.drive.shape[1] for b in rows)
    drive = np.zeros((len(rows[0].bank.mass_kg), width))
    for bank in rows:
        drive[:, :bank.drive.shape[1]] += bank.drive
    return replace(rows[0], drive=drive)


def _work(row, tracks):
    from .modal_energy_objects import bank_key

    work = np.zeros_like(row.power_w)
    for component in row.banks:
        starts, deltas = tracks[bank_key(component)]
        index = bisect_right(starts, component.start) - 1
        offset = component.start - starts[index]
        width = component.drive.shape[1]
        delta = deltas[index][:, offset:offset + width]
        work[:width] += _project(component.bank, component.drive, delta)
    return work


def _project(bank, component, delta):
    return np.einsum('i,ij,ij->j', bank.mass_kg, component, delta)


def _steps(bank):
    modes = np.column_stack((bank.frequency_hz, bank.rt60_s, bank.mass_kg,
                             np.zeros(len(bank.mass_kg))))
    return forced_coefficients(modes, SR)


def _advance(steps, state, gap, drive):
    delta = np.zeros_like(drive)
    if not drive.shape[1]:
        return delta
    for i, step in enumerate(steps):
        initial = _free(step, state[i], gap)
        delta[i], state[i] = _increments(step, initial, drive[i])
    return delta


def _free(step, state, gap):
    if not gap:
        return state
    omega, gamma = step[6:]
    a, b, d, _ = _zoh(omega, gamma, gap / SR)
    x, y = state
    return a*x + b*y, d*y - omega**2*b*x


def signed_work(bank, drive, component):
    """Exact ZOH displacement increments on the combined modal trajectory."""
    work = np.zeros(component.shape[1])
    for i, step in enumerate(_steps(bank)):
        if np.any(component[i]):
            delta, _ = _increments(step, (0., 0.), drive[i, :len(work)])
            work += bank.mass_kg[i] * component[i] * delta
    return work


def _increments(step, initial, acceleration):
    from ..core.filters import lfilter

    a, b, c, d, q, v = step[:6]
    x, y = initial
    det = a*d - b*c
    denom = [1., -a-d, det]
    position, _ = lfilter([q, b*v - d*q], denom, acceleration,
                          zi=[a*x + b*y, -det*x])
    velocity, _ = lfilter([v, c*q - a*v], denom, acceleration,
                          zi=[c*x + d*y, -det*y])
    return np.diff(position, prepend=x), (position[-1], velocity[-1])
