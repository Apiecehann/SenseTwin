"""Run with python -m to regenerate paired continuous propagation trials."""

import json
from pathlib import Path
from functools import partial

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.continuous_string import (
    field_error, refine,
)
from tests.sensors.pbr_engine.string_reference import reference
from tests.sensors.pbr_engine.string_reference_case import CASES, RATE, SAMPLES
from tests.sensors.pbr_engine.string_reference_metrics import errors, failures
from tests.sensors.pbr_engine.string_reference_trials import SPANS, STEPS
from tests.sensors.pbr_engine.test_continuous_string import trial


def estimate(other, result, case):
    delta = errors(result, other)
    bad = failures(delta)
    if not np.all(result["jump"] <= [1e-13, 1e-10, 1e-13]):
        bad.append("reference update")
    return port_estimate(other, result, case, delta, bad)


def port_estimate(other, result, case, delta, bad):
    rms = field_error(other, result, 1+(case == "pair"))
    if not np.all(rms <= [1e-6, 1e-3]):
        bad.append("field")
    force = abs(other["force"]-result["force"]).max()
    if not force <= 1e-3:
        bad.append("force")
    return dict(delta=delta, field=rms.tolist(), force_n=force, failed=bad)


def compare(case, dynamic, ref):
    run = partial(trial, case, dynamic)
    check = partial(estimate, case=case)
    bounds = (0., (SAMPLES-1)/RATE)
    result, attempts = refine(run, check, bounds, 3, 64)
    actual = errors(result, ref)
    return dict(attempts=attempts, actual=actual, missed=failures(actual),
                events_s=result["events"].tolist(),
                peak_strain=result["strain"].max(),
                pick_j=result["pick_work"][-1],
                nut_j=result["nut_work"][-1],
                second_j=result["second_energy"][-1])


def main():
    data = dict(spans=SPANS, steps=STEPS)
    for case in CASES:
        ref = reference(case, SPANS, STEPS)
        fixed = compare(case, False, ref)
        dynamic = compare(case, True, ref)
        data[case] = dict(fixed=fixed, dynamic=dynamic)
        print(case, fixed["actual"], dynamic["actual"], flush=True)
    path = Path(__file__).with_name("test_continuous_string_results.json")
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",
                    encoding="utf8")


if __name__ == "__main__":
    main()
