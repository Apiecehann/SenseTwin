"""Enumerate every G1 solver exception in a rejected D04 optical run, without producing images."""

import argparse
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.inspect_twin26 import inspect_case
from sensetwin.envs.sim2real_bench.current import digest
from sensetwin.envs.sim2real_bench.multimodal.pipeline import publish
from sensetwin.envs.sim2real_bench.multimodal.signals import g1, newton_contacts, organize, solve_g1_surface


def scan(rows, phase, gel):
    errors = []
    counts = []
    for side in (0, 1):
        selected = rows[rows[:, 1] == side]
        indices = np.unique(selected[:, 0]).astype(int)
        counts.append(len(indices))
        for i in indices:
            points = selected[selected[:, 0] == i]
            try:
                solve_g1_surface(gel, points)
            except ValueError as exc:
                if str(exc) != "Contact outside the finite-element model range":
                    raise
                errors.append(
                    dict(
                        pad=side,
                        step=int(i),
                        phase=str(phase[i]),
                        load_N=float(points[:, 4].sum()),
                        error=str(exc),
                    )
                )
    return dict(loaded_frames_by_pad=counts, failures=errors)


def audit(base):
    base = Path(base).resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        record, _ = inspect_case(base, base / "progress/D04.json", Path(tmp), False)
    if (
        record["code"] != "D04"
        or record["stage"] != "incomplete"
        or record["expert"]["passed"] is not True
        or len(record["episodes"]) != 2
        or any(
            "outside the finite-element model range" not in e.get("error", "")
            for e in record["episodes"].values()
        )
    ):
        raise ValueError("Expected an accepted D04 pair rejected by the optical solver")
    result = dict(
        controller=record["expert"].get("controller_pilot", "original"),
        version=record["version"],
        task_lock=record["expert"]["lock_sha256"],
        optics_lock=digest(ROOT / "configs/twin26/optics.lock.json"),
        signal_code=digest(ROOT / "sensetwin/envs/sim2real_bench/multimodal/signals.py"),
        diagnostic_only=True,
        episodes={},
    )
    for name, episode in record["episodes"].items():
        if Path(name).name != name:
            raise ValueError("Unexpected D04 episode")
        k = "D04/" + name + "/contact_stream.npz"
        path = base / record["raw"] / k
        sha = record["inventory"][k]["sha256"]
        if digest(path) != sha:
            raise ValueError("Unexpected contact stream")
        with np.load(path, allow_pickle=False) as z:
            phase = z["phase"]
            rows, _, _ = organize(newton_contacts(z, len(phase), False), len(phase), False)
        output = scan(rows, phase, g1())
        first = next(iter(output["failures"]), None)
        if (
            not first
            or f"pad {first['pad']}, step {first['step']}, load {first['load_N']:.3f} N: {first['error']}"
            not in episode["error"]
        ):
            raise ValueError("Could not reproduce original G1 failure")
        result["episodes"][name] = dict(contact_stream_sha256=sha, **output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.resolve().is_relative_to(args.base.resolve() / "raw"):
        parser.error("Use a separate JSON report outside raw inputs")
    report = audit(args.base)
    publish(args.output, report)
    for name, e in report["episodes"].items():
        print(name, e["loaded_frames_by_pad"], [(r["step"], round(r["load_N"], 2)) for r in e["failures"]])
