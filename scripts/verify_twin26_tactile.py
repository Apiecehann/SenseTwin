"""Audit each optical pad against its synchronized contact samples, including off-face loads."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import h5py

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.current import digest, read
from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout
from sensetwin.envs.sim2real_bench.multimodal.pipeline import publish
from sensetwin.envs.sim2real_bench.multimodal.signals import organize, DUAL, SINGLE


def pad_stats(all_forces, in_face, changed):
    outside = all_forces - in_face
    if (
        not np.isfinite(outside).all()
        or np.any(outside < -1e-9)
        or np.any(in_face < 0)
        or changed.shape != in_face.shape
        or changed.dtype.kind != "b"
    ):
        raise ValueError("Invalid pad contact stream")
    if np.any(changed & (in_face == 0)):
        raise ValueError("Image response with no in-face force")
    total = all_forces.sum()
    missing = (~changed) & (in_face > 0)
    return dict(
        contact_frames=int((all_forces > 0).sum()),
        loaded_frames=int((in_face > 0).sum()),
        response_frames=int(changed.sum()),
        outside_frames=int((outside > 1e-9).sum()),
        only_outside_frames=int(((outside > 1e-9) & (in_face == 0)).sum()),
        unchanged_under_load=np.flatnonzero(missing).tolist(),
        unchanged_peak_N=float(in_face[missing].max(initial=0.0)),
        excluded_load_fraction=float(outside.sum() / total) if total > 0 else None,
        sampled_load_sum_N=float(total),
        outside_load_sum_N=float(outside.sum()),
    )


def inspect(ep, task, report):
    n = len(ep["timestamp"])
    s = ep["observation.sensors"]
    pads = pilot_layout(task, report["render"].get("arm_pilot"), historical_pads=True)[3]
    dual = task.embodiment == "piper_neote"
    names = DUAL if dual else SINGLE
    expected = {names[p] for p in pads}
    if {k.split(":", 1)[1] for k in s if k.startswith("tactile_raw:")} != expected:
        raise ValueError("Missing or unexpected optical pad")
    if not pads:
        return dict(pads={}, status="no_pad_source", frames=n)
    raw = ep["native/contact_rows"]
    rows = raw[:]
    selected, load, count = organize(rows, n, dual)
    if (
        count != report["excluded"]
        or count != raw.attrs["excluded_from_face"]
        or not np.array_equal(load[:, pads], ep["native/normal_load_N"][:])
    ):
        raise ValueError("Different archived normal forces")
    total = np.zeros_like(load)
    np.add.at(total, tuple(rows[:, :2].astype(int).T), rows[:, 4])
    result = dict(pads={}, status="optical_simulation", frames=n, contacts=len(rows), outside=count)
    for j in pads:
        name = names[j]
        pad = s["tactile_raw:" + name]
        ref = pad["reference"][:]
        changed = np.concatenate(
            [np.any(pad["values"][k : k + 32] != ref, axis=(1, 2, 3)) for k in range(0, n, 32)]
        )
        stats = pad_stats(total[:, j], load[:, j], changed)
        if stats["response_frames"] != report["contacts"][name]:
            raise ValueError("Optical response count changed")
        result["pads"][name] = stats
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.suffix != ".json" or any(
        args.output.resolve().is_relative_to(f.resolve()) for f in args.folders
    ):
        ap.error("Write diagnostics outside the capture folders")
    result = {}
    geometry = []
    for base in args.folders:
        for p in sorted((base / "progress").glob("*.json")):
            record = read(p)
            task = resolve_task(record["code"])
            for name, ep in record["episodes"].items():
                if not ep.get("loadable"):
                    continue
                if Path(name).name != name:
                    raise ValueError("Invalid episode")
                path = base / "shards" / f"{task.code}-{name}.h5"
                sha = digest(path)
                if sha != ep["sha256"] or ep != read(path.with_suffix(".json")) or sha in result or sha in geometry:
                    raise ValueError("Duplicate or unverified tactile shard")
                with h5py.File(path) as f:
                    if json.loads(f.attrs["manifest"])["source"] != ep["source"]:
                        raise ValueError("Unverified tactile source")
                    if ep.get("modality_requirement") == "geometry_only":
                        from sensetwin.envs.sim2real_bench.multimodal.archive import check_geometry_profile

                        check_geometry_profile(f, ep)
                        geometry.append(sha)
                        continue
                    item = inspect(f["episode_0000"], task, ep)
                result[sha] = dict(folder=base.name, task=task.code, episode=name, **item)
                print(base.name, task.code, name, item["status"], flush=True)
    if not result and not geometry:
        raise ValueError("No loadable pilot records")
    pads = [p for a in result.values() for p in a["pads"].values()]
    publish(
        args.output,
        dict(
            records=result,
            **({"geometry_only": geometry} if geometry else {}),
            pads=len(pads),
            pad_frames=sum(a["frames"] * len(a["pads"]) for a in result.values()),
            responding=sum(p["response_frames"] for p in pads),
            loaded=sum(p["loaded_frames"] for p in pads),
            no_pad_source=sum(not a["pads"] for a in result.values()),
        ),
    )


if __name__ == "__main__":
    main()
