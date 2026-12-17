"""Re-render one completed MuJoCo pilot from its recorded evidence. Never collect a new case."""

import argparse
import json
from pathlib import Path
import tempfile
import shutil
import sys

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.current import digest, read
from sensetwin.envs.sim2real_bench.multimodal.pipeline import collect, publish, validate_record
from sensetwin.envs.sim2real_bench.multimodal.studio import FELT_SHA


def compare(old, new, *, wrist_only=False):
    """Require exact equality for controller and sensor data independent of the renderer."""
    with h5py.File(old, "r") as a, h5py.File(new, "r") as b:
        before, after = a["episode_0000"], b["episode_0000"]
        checked = []
        contract = json.loads(b.attrs.get("manifest", "{}")).get("sim2real_contract", {})
        geometry_only = contract.get("modality_requirement") == "geometry_only"

        def match(name, item):
            if not isinstance(item, h5py.Dataset):
                return
            if wrist_only and name == "observation.sensors/depth:wrist/camera_to_world_m":
                return
            if name.startswith(
                (
                    "observation.images.wrist" if wrist_only else "observation.images.",
                    "observation.sensors/pointcloud_fused:",
                )
            ):
                return
            if name.startswith(
                "observation.sensors/depth:wrist/" if wrist_only else "observation.sensors/depth:"
            ) and name.endswith(("/values", "/valid")):
                return
            if geometry_only and (
                name.startswith(("observation.sensors/tactile_", "observation.sensors/audio:"))
                or name in ("native/contact_rows", "native/normal_load_N")
            ):
                return
            other = after[name]
            if item.shape != other.shape or item.dtype != other.dtype:
                raise ValueError("Layout changed: " + name)
            if item.ndim == 0:
                np.testing.assert_array_equal(item[()], other[()])
            else:
                for j in range(0, len(item), 64):
                    if not np.array_equal(item[j : j + 64], other[j : j + 64]):
                        raise ValueError("Replay differs outside the visual inputs: " + name)
            checked.append(name)

        before.visititems(match)
        evidence = "native/beads/forces" if "native/beads/forces" in before else "native/contact_rows"
        if geometry_only:
            evidence = "native/state"
        if not {"action", "timestamp", "observation.state", "native/command", evidence}.issubset(checked):
            raise ValueError("Missing state, time, command or contact evidence")
        return checked


def refresh(base, output, code, case=0):
    task = resolve_task(code)
    key = code if case == 0 else f"{code}-{case}"
    if output == base or output.is_relative_to(base):
        raise ValueError("Use a new, independent output directory")
    source = base / "progress" / (key + ".json")
    record = read(source)
    validate_record(task, record["expert"], case)
    if (
        record["stage"]
        not in (
            ("kinematic_readback", "pilot_readback")
            if code == "A02"
            else ("pilot_readback", "fixture_readback")
        )
        or record["raw"] != "raw/" + key
        or record["expert"]["passed"] is not True
        or len(record["episodes"]) != 1
    ):
        raise ValueError("Need one completed pilot")
    name, episode = next(iter(record["episodes"].items()))
    if episode["render"]["backend"] != "mujoco_egl" or Path(name).name != name:
        raise ValueError("Expected MuJoCo replay")
    old = base / "shards" / f"{code}-{name}.h5"
    if digest(old) != episode["sha256"]:
        raise ValueError("Source shard changed")
    directory = output / "raw" / key
    directory.parent.mkdir(parents=True, exist_ok=True)
    raw = base / record["raw"]
    # Skip only the camera replay and its receipt. Keep native trials and their logs.
    generated = {"bulb", "swipe", "piper", "rose", "fixture", "chip_render", "arm_render", "beads"}
    excluded = {stem + ext for stem in generated for ext in (".npz", ".source.json")}
    with tempfile.TemporaryDirectory(dir=directory.parent) as work:
        stage = Path(work) / key
        for rel, info in record["inventory"].items():
            path = (raw / rel).resolve()
            if not path.is_relative_to(raw) or digest(path) != info["sha256"]:
                raise ValueError("Trial evidence changed: " + rel)
            if rel in excluded:
                continue
            if directory.exists():
                if digest(directory / rel) != info["sha256"]:
                    raise ValueError("Destination contains another trial")
            else:
                (stage / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, stage / rel)
                if digest(stage / rel) != info["sha256"]:
                    raise IOError("Copy mismatch")
        if not directory.exists():
            stage.rename(directory)
    current = collect(
        task,
        output,
        case=case,
        inspect_only=True,
        pad_pilot=record.get("pad_pilot"),
        arm_pilot=record.get("arm_pilot"),
    )
    if current["stage"] != record["stage"]:
        raise ValueError(current.get("error") or str(current["episodes"])[:400])
    new = current["episodes"][name]
    if new["render"].get("lab_surface_sha256") != FELT_SHA:
        raise ValueError("Wrong background revision")
    fresh = output / "shards" / old.name
    wrist_only = (code in ("A02", "T01", "T04", "T05") or bool(record.get("arm_pilot"))) and episode[
        "render"
    ].get("studio") == "lab_felt_v5_heightfield"
    checked = compare(old, fresh, wrist_only=wrist_only)
    receipt = dict(
        previous=str(base),
        progress_sha256=digest(source),
        source_sha256=episode["sha256"],
        sha256=new["sha256"],
        unchanged_arrays=checked,
        wrist_only=wrist_only,
        mesh=FELT_SHA,
        case=case,
        code=code,
    )
    publish(output / "reprojection" / (key + ".json"), receipt)
    print(code, new["frames"], len(checked), new["preview"]["png"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("code")
    p.add_argument("--case", type=int, default=0)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    refresh(a.base.resolve(strict=True), a.output.resolve(), a.code, a.case)
