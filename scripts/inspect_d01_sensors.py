"""Compare two D01 transducers against one Newton solve. No camera replay or new task rollout."""

import argparse
from pathlib import Path
import sys
import shutil
import tempfile

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.current import digest, read
from sensetwin.envs.sim2real_bench.multimodal.archive import read_native, readback, write_shard
from sensetwin.envs.sim2real_bench.multimodal.pipeline import publish, instructions
from sensetwin.envs.sim2real_bench.multimodal.preview import render_preview
from sensetwin.envs.sim2real_bench.multimodal.signals import SINGLE
from sensetwin.envs.sim2real_bench.multimodal.stack_data import AUDIO, PAIR_NAMES, SUB, HZ
from scripts.verify_twin26_audio import verify_source


def unchanged(before, after):
    names = [
        "timestamp",
        "action",
        "observation.state",
        "native/command",
        "native/state",
        "native/phase",
        "observation.sensors/force:jaw_6d/values",
        "observation.images.scene",
        "observation.images.wrist",
    ]
    for cam in ("scene", "wrist"):
        names.extend(
            f"observation.sensors/depth:{cam}/{k}" for k in ("values", "K", "camera_to_world_m", "timing")
        )
    names.extend("observation.sensors/pointcloud_fused:workspace/" + k for k in ("values", "source_pixel"))
    for k in names:
        if not np.array_equal(before[k][:], after[k][:]):
            raise ValueError("D01 non-sensor difference " + k)
    return names


def variation(ep, carry):
    changes = []
    unloaded = []
    for pad in SINGLE:
        g = ep["observation.sensors/tactile_raw:" + pad]
        images = g["values"][:]
        unloaded.append(np.flatnonzero(carry & np.all(images == g["reference"][:], axis=(1, 2, 3))).tolist())
        changes.append(abs(np.diff(images.astype("i2"), axis=0)).mean(axis=(1, 2, 3)))
    # Both endpoints must be in a carry segment.
    values = np.stack(changes, axis=1)[carry[:-1] & carry[1:]]
    return dict(
        mean_change=float(values.mean()),
        p95_change=float(np.percentile(values, 95)),
        blank_during_carry=unloaded,
        compared_pad_pairs=values.size,
    )


def compare(base, dest, name, report):
    folder = base / "raw/D01/D01" / name
    current = base / "shards" / ("D01-" + name + ".h5")
    record = read(base / "raw/D01/result.json")
    task = resolve_task("D01")
    if report["sha256"] != digest(current) or report["audio"] != AUDIO:
        raise ValueError("Wrong D01 pilot")
    for key, sha in report["source"]["evidence"].items():
        if Path(key).name != key or digest(folder / key) != sha:
            raise ValueError("D01 mismatched raw stream")
    status = readback(current, expected=report["source"])
    assert status["frames"] == report["frames"]
    # Reconstruct the former last-sample/spherical-shoe baseline solely for
    # this A/B. Temporary comparison shards never enter any pilot index.
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        baseline = Path(tmp) / current.name
        data = read_native(folder, False)
        write_shard(baseline, task, record, data, episode=name, instruction=instructions("D01", folder), historical_stack=True)
        old = readback(baseline)
        previews = [
            render_preview(baseline, old, dest / "media"),
            render_preview(current, status, dest / "media"),
        ]
        for ext in ("mp4", "png"):
            if previews[1][ext + "_sha256"] != report["preview"][ext + "_sha256"]:
                raise ValueError("D01 preview regeneration mismatch")
        with h5py.File(baseline) as first, h5py.File(current) as second:
            a, b = first["episode_0000"], second["episode_0000"]
            same = unchanged(a, b)
            phase = b["native/phase"].asstr()[:]
            carry = np.array([p.startswith("move_") for p in phase])
            events = []
            impacts = b["native/stack/impacts"][:]
            driver = b["native/stack/driver"][:]
            energy = a["observation.sensors/audio:mic/energy_J"][:]
            for k, pair in zip(*np.nonzero(impacts)):
                sec = (k + 1) / HZ
                events.append(
                    dict(
                        pair=PAIR_NAMES[pair],
                        seconds=sec,
                        frame=int((k + 1) // SUB),
                        closing_mm_s=1000 * driver[k + SUB, pair, 1],
                        energy_uJ=float(1e6 * impacts[k, pair]),
                    )
                )
            before = variation(a, carry)
            after = variation(b, carry)
            before["excited_frames"] = int(np.count_nonzero(energy[carry]))
            after["excited_frames"] = int(np.count_nonzero(impacts.sum(1).reshape(-1, SUB).sum(1)[carry]))
            before["carry_fraction"] = float(energy[carry].sum() / energy.sum())
            after["carry_fraction"] = float(impacts[np.repeat(carry, SUB)].sum() / impacts.sum())
            starts = np.flatnonzero(carry & ~np.roll(carry, 1)).tolist()
            ends = np.flatnonzero(carry & ~np.roll(carry, -1)).tolist()
            if len(starts) != 2 or len(ends) != 2:
                raise ValueError("Unexpected D01 phases")
            grip = driver[:-SUB, :6, 0].reshape(-1, 2, 3).sum(2)
            mean = grip.reshape(-1, SUB, 2).mean(1)
            if not np.allclose(mean, b["native/normal_load_N"][:], atol=1e-8, rtol=0):
                raise ValueError("D01 loads diverged")
            peak = int(np.argmax(grip.max(1) * np.repeat(carry, SUB)))
            release = read(folder / "result.json")
            return dict(
                episode=name,
                order=release["row"]["target"],
                passed=release["passed"],
                frames=len(phase),
                unchanged=same,
                before=before,
                after=after,
                events=events,
                carry=list(zip(starts, ends)),
                peak_tick=peak,
                peak_frame=peak // SUB,
                peak_N=float(grip[peak].max()),
                load_N=mean.round(4).tolist(),
                old_load_N=a["native/normal_load_N"][:].round(4).tolist(),
                before_preview=previews[0],
                after_preview=previews[1],
                source=report["source"],
                corrected_sha256=status["sha256"],
                audio=verify_source(b, "D01"),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest == args.base.resolve() or dest.is_relative_to((args.base / "raw").resolve()):
        raise ValueError("Use a separate comparison directory")
    dest.mkdir(parents=True, exist_ok=True)
    progress = read(args.base / "progress/D01.json")
    if progress["stage"] != "pilot_readback" or len(progress["episodes"]) != 2:
        raise ValueError("Expected both D01 orders")
    results = []
    for name, report in sorted(progress["episodes"].items()):
        if Path(name).name != name:
            raise ValueError("Unexpected D01 trajectory")
        row = compare(args.base, dest, name, report)
        results.append(row)
        print(row["order"], row["before"], row["after"], flush=True)
    publish(dest / "comparison.json", results)
    shutil.copy2(args.base / "progress/D01.json", dest / "D01.json")
    page = Path(__file__).with_name("d01_sensors.html").read_text(encoding="utf8")
    data = (dest / "comparison.json").read_text(encoding="utf8").replace("<", r"\u003c")
    (dest / "index.html").write_text(page.replace("__D01__", data), encoding="utf8")


if __name__ == "__main__":
    main()
