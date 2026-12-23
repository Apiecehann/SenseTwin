"""Experimental 12 ms proxy gates, separate from full A05 qualification."""

import numpy as np

from .string_reference_case import RATE

LIMITS = dict(pressure_rel=1e-3, bridge_rel=1e-3, phase_rad=1e-3,
              pick_work_rel=1e-5, nut_work_rel=1e-5, strain_rel=.01,
              second_energy_rel=.01, sample_mismatch=0,
              max_balance_j=1e-10, block_fraction=1.)
ZERO_J = 1e-13


def _phase(p, ref):
    spectrum = np.fft.rfft(ref)
    peak = 1 + abs(spectrum[1:]).argmax()
    return abs(np.angle(np.fft.rfft(p)[peak] * spectrum[peak].conj()))


def _event_error(trial, ref):
    if len(trial) != len(ref):
        return dict(sample_mismatch=1, event_s=None)
    shift = np.ceil(RATE*trial) - np.ceil(RATE*ref)
    return dict(sample_mismatch=int(np.count_nonzero(shift)),
                event_s=float(abs(trial - ref).max(initial=0)))


def balance(trial):
    energy = trial["energy"]
    pick, nut = trial["pick_work"], trial["nut_work"]
    residual = abs(energy - pick - nut)
    scale = abs(energy[-1]) + abs(pick[-1]) + abs(nut[-1])
    return dict(max_balance_j=residual.max(), block_j=residual[-1],
                block_fraction=residual[-1] / (ZERO_J + 1e-10 * scale))


def _work_errors(trial, ref):
    result = {}
    for key in ("pick_work", "nut_work", "second_energy"):
        expected = ref[key][-1]
        delta = abs(trial[key][-1] - expected)
        result[key + "_j"] = delta
        result[key + "_rel"] = delta / abs(expected) if expected else None
    return result


def errors(trial, ref):
    """Compare physical observations on the same receiver clock."""
    np.testing.assert_allclose(trial["time"], ref["time"], rtol=1e-12)
    result = balance(trial)
    result.update(_event_error(trial["events"], ref["events"]))
    result.update(_work_errors(trial, ref))
    result["phase_rad"] = _phase(trial["pressure"], ref["pressure"])
    result["strain_rel"] = abs(trial["strain"].max()/ref["strain"].max()-1)
    for key in ("pressure", "bridge"):
        diff = trial[key] - ref[key]
        result[key + "_rel"] = np.linalg.norm(diff) / np.linalg.norm(ref[key])
    result["pressure_pa"] = abs(trial["pressure"] - ref["pressure"]).max()
    return result


def _passes(result, key):
    if result[key] is None:
        return result[key[:-4] + "_j"] <= ZERO_J
    return result[key] <= LIMITS[key]


def failures(result):
    return [key for key in LIMITS if not _passes(result, key)]
