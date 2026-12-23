"""Regenerate the refinement evidence with python -m on this module."""

import json
from pathlib import Path

from .string_reference import reference
from .string_reference_case import CASES
from .string_reference_metrics import LIMITS, balance, errors, failures

SPANS = 1280
STEPS = 1536


def compare(coarse, fine):
    diff = errors(coarse, fine)
    return dict(errors=diff, failed=failures(diff))


def report(case):
    medium = reference(case, SPANS, 192)
    space = [compare(reference(case, SPANS//2, 192), medium),
             compare(medium, reference(case, 2*SPANS, 192))]
    time = []
    for steps in (384, 768, STEPS):
        fine = reference(case, SPANS, steps)
        time.append(compare(medium, fine))
        medium = fine
    return dict(space=space, time=time, fine_balance=balance(medium),
                events_s=medium["events"].tolist(),
                peak_strain=medium["strain"].max(),
                pick_j=medium["pick_work"][-1],
                nut_j=medium["nut_work"][-1],
                second_j=medium["second_energy"][-1])


def main():
    data = dict(limits=LIMITS, space_spans=[640, 1280, 2560],
                time_steps=[192, 384, 768, STEPS],
                space_fixed_steps=192, time_fixed_spans=SPANS)
    for case in CASES:
        data[case] = report(case)
        print(case, data[case]["fine_balance"], flush=True)
    Path(__file__).with_name("string_reference_observations.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
