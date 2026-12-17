"""Single-goal D01 collection using the pinned painted blocks, controller and score."""

import json
import os
from pathlib import Path
import runpy
import sys


ORDER = "RYB"
INSTRUCTION = "Stack the yellow block on the red block, then place the blue block on the yellow block."


def fixed_row(row):
    """The upstream rows contain physical block poses, independent of order."""
    if row["task"] != "D01" or len(row["poses"]) != 3:
        raise ValueError("Invalid D01 layout")
    return dict(row, target=ORDER, instruction=INSTRUCTION)


def verify_result(source, case):
    key = json.loads((source / "plan.json").read_text())["D01"][case][0]
    path = source / "D01" / key
    result = json.loads((path / "result.json").read_text())
    row = json.loads((source / "paint.json").read_text())[key]
    if result["row"] != row or fixed_row(row) != row:
        raise ValueError("D01 must use red, yellow, blue from bottom to top")
    metrics = result["metrics"]
    passed = result["passed"] is True and not metrics["bad"] and 0 <= metrics["xy_mm"] < 10
    return dict(
        task="D01", slot=case, key=key, attempt=0, accepted=passed,
        results=[dict(result, accepted=passed)], paths=[f"D01/{key}"],
    )


def main(case):
    from scripts._cuda_env import ensure_venv_cuda_ld_path

    ensure_venv_cuda_ld_path()
    home = Path.cwd()
    source = home / "geometry"
    sys.path[:0] = [str(source), str(home / "depth100")]
    import sensetwin.envs.sim2real_bench as bench

    bench.__path__.insert(0, str(home / "code/sensetwin/envs/sim2real_bench"))
    key = json.loads((source / "plan.json").read_text())["D01"][case][0]
    # The two upstream rows share each layout. Keep one seed and its physical
    # poses, even for layouts whose original pair contained no RYB example.
    plan = source / "paint.json"
    rows = json.loads(plan.read_text())
    a, b = rows[key + "0"], rows[key + "1"]
    if any(a[field] != b[field] for field in ("seed", "poses")):
        raise ValueError("D01 layout rows disagree")
    plan.write_text(json.dumps({key: fixed_row(a)}))
    script = source / "paint_collect.py"
    os.chdir(source)
    sys.argv = [str(script), "D01", key]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main(int(sys.argv[1]))
