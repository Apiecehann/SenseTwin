"""Per-pad D04 diagnostics on the original clock. Missing indices have no image rows."""

import json
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np

from ..current import digest, read
from ..tactile_diff import compute_tactile_diff_u8
from .cabinet_data import CabinetDataset
from .signals import SINGLE, g1, organize, solve_g1_surface, xense_frames

GROUP = "diagnostic_optics"
SCHEMA = "twin26.d04.indexed_g1.v1"
RANGE_ERROR = "Contact outside the finite-element model range"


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
                if str(exc) != RANGE_ERROR:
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


def valid_steps(n, side, failures):
    invalid = [f["step"] for f in failures if f["pad"] == side]
    if len(set(invalid)) != len(invalid) or any(i < 0 or i >= n for i in invalid):
        raise ValueError("Invalid optical failure index")
    return np.delete(np.arange(n, dtype=np.int32), np.asarray(invalid, dtype=int))


def render_recovered(rows, n, side, failures, device):
    """Map individual FE evaluations to compact image rows. The original decision index is stored separately."""
    steps = valid_steps(n, side, failures)
    if len(steps) == 0:
        raise ValueError("No recoverable optical samples")
    points = rows[(rows[:, 1] == side) & np.isin(rows[:, 0], steps)].copy()
    points[:, 0] = np.searchsorted(steps, points[:, 0])
    images, ref, peaks = xense_frames(points, len(steps), side, device)
    return steps, images, ref, peaks


def write_indexed(ep, parent_sha, failure, device):
    from .archive import save

    n = len(ep["timestamp"])
    rows, loads, _ = organize(ep["native/contact_rows"][:], n, False)
    if not np.allclose(loads, ep["native/normal_load_N"][:]):
        raise ValueError("D04 source loads changed")
    audit = scan(rows, ep["native/phase"].asstr()[:], g1())
    first = next(iter(audit["failures"]), None)
    if (
        not first
        or f"pad {first['pad']}, step {first['step']}, load {first['load_N']:.3f} N: {first['error']}"
        not in failure
    ):
        raise ValueError("Original D04 failure did not reproduce")
    group = ep.create_group(GROUP)
    group.attrs.update(
        schema=SCHEMA,
        parent_sha256=parent_sha,
        audit=json.dumps(audit),
        hardware_calibrated=False,
        source="G1_FEM_Xense_Taxim",
        assumed_shoe_radius_mm=100.0,
    )
    for side, name in enumerate(SINGLE):
        steps, images, ref, peaks = render_recovered(rows, n, side, audit["failures"], device)
        pad = group.create_group(name)
        pad["step"] = steps
        pad["reference"] = ref
        pad["peak_mm"] = peaks
        save(pad, "values", images)
        diff = pad.create_dataset(
            "diff", images.shape, dtype="u1", chunks=(1, 224, 224, 3), compression="lzf"
        )
        for i in range(0, len(steps), 32):
            diff[i : i + 32] = compute_tactile_diff_u8(images[i : i + 32], ref)


def verify_index(ep, expected_parent):
    group = ep[GROUP]
    n = len(ep["timestamp"])
    audit = json.loads(group.attrs["audit"])
    if (
        group.attrs["schema"] != SCHEMA
        or group.attrs["parent_sha256"] != expected_parent
        or set(group) != set(SINGLE)
        or not audit["failures"]
        or group.attrs["hardware_calibrated"]
        or group.attrs["source"] != "G1_FEM_Xense_Taxim"
        or group.attrs["assumed_shoe_radius_mm"] != 100.0
    ):
        raise ValueError("Invalid D04 diagnostic provenance")
    loads = ep["native/normal_load_N"][:]
    phase = ep["native/phase"].asstr()[:]
    if np.count_nonzero(loads, axis=0).tolist() != audit["loaded_frames_by_pad"]:
        raise ValueError("D04 contact count mismatch")
    for f in audit["failures"]:
        step, side = f["step"], f["pad"]
        if (
            not 0 <= step < n
            or side not in (0, 1)
            or f["error"] != RANGE_ERROR
            or phase[step] != f["phase"]
            or loads[step, side] <= 0
            or not np.isclose(loads[step, side], f["load_N"])
        ):
            raise ValueError("Unexpected optical exclusion")
    lookup = {}
    for side, name in enumerate(SINGLE):
        pad = group[name]
        steps = valid_steps(n, side, audit["failures"])
        ref = pad["reference"][:]
        peaks = pad["peak_mm"][:]
        shape = (len(steps), 224, 224, 3)
        if (
            not np.array_equal(steps, pad["step"][:])
            or ref.shape != shape[1:]
            or ref.dtype != np.uint8
            or any(pad[k].shape != shape or pad[k].dtype != np.uint8 for k in ("values", "diff"))
            or peaks.shape != steps.shape
            or not np.all(np.isfinite(peaks))
            or np.any(peaks < 0)
            or not np.array_equal(peaks > 0, loads[steps, side] > 0)
        ):
            raise ValueError("Misaligned D04 optical frames")
        lookup[name] = {int(k): j for j, k in enumerate(steps)}
    return lookup, audit


class CabinetOpticalDataset(CabinetDataset):
    """One decision at a time. Only successful pads occur in the dictionary for this step."""

    def __init__(self, path, parent_sha):
        super().__init__(path)
        with h5py.File(self.path, "r") as f:
            self.lookup, self.audit = verify_index(f["episode_0000"], parent_sha)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        with h5py.File(self.path, "r") as f:
            ep = f["episode_0000"]
            item["timestamp"] = ep["timestamp"][index]
            item["tactile_by_pad"] = {
                name: ep[GROUP][name]["values"][positions[index]]
                for name, positions in self.lookup.items()
                if index in positions
            }
        return item


def check_recovered(path, parent):
    from .archive import readback
    from sensetwin.learning.twin26.data_manifest import DatasetContractError, require_current_dataset

    result = readback(path, expected=parent["source"], cabinet_failure=parent["optical_failure"])
    try:
        require_current_dataset(path)
    except DatasetContractError:
        pass
    else:
        raise ValueError("Training accepted partial D04 optics")
    dataset = CabinetOpticalDataset(path, parent["sha256"])
    with h5py.File(path, "r") as f:
        ep = f["episode_0000"]
        for name, positions in dataset.lookup.items():
            pad = ep[GROUP][name]
            ref = pad["reference"][:]
            for i in range(0, len(positions), 32):
                raw = pad["values"][i : i + 32]
                diff = pad["diff"][i : i + 32]
                unloaded = pad["peak_mm"][i : i + 32] == 0
                if (raw[unloaded] != ref).any() or not np.array_equal(
                    diff, compute_tactile_diff_u8(raw, ref)
                ):
                    raise ValueError("Unexpected D04 reference or optical difference")
        joint = set.intersection(*(set(v) for v in dataset.lookup.values()))
        for step in {
            min(joint),
            max(joint),
            parent["peak_frame"],
            *[f["step"] for f in dataset.audit["failures"]],
        }:
            item = dataset[step]
            if (
                item["timestamp"] != ep["timestamp"][step]
                or not np.array_equal(item["actions"][0], ep["action"][step])
                or set(item["tactile_by_pad"]) != {k for k, v in dataset.lookup.items() if step in v}
            ):
                raise ValueError("D04 inspection loader lost decision alignment")
    result["indexed_optics"] = dict(
        parent_sha256=parent["sha256"],
        paired_steps=len(joint),
        shape_per_pad=[224, 224, 3],
        available={k: len(v) for k, v in dataset.lookup.items()},
        **dataset.audit,
    )
    return result


def recover(parent, cache, device="cuda:0"):
    from .pipeline import publish
    from .preview import render_preview

    source = Path(parent["path"])
    if (
        parent.get("code") != "D04"
        or parent.get("loadable") is not False
        or not parent.get("diagnostic_readback")
        or parent.get("training_admitted") is not False
        or digest(source) != parent["sha256"]
    ):
        raise ValueError("Expected intact D04 diagnostic")
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / source.name
    receipt = target.with_suffix(".json")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            stage = Path(temp) / target.name
            shutil.copyfile(source, stage)
            with h5py.File(stage, "r+") as f:
                write_indexed(f["episode_0000"], parent["sha256"], parent["optical_failure"], device)
            result = check_recovered(stage, parent)
            publish(receipt, result)
            stage.replace(target)
    else:
        if not receipt.exists() or digest(target) != read(receipt)["sha256"]:
            raise ValueError("Unverified D04 optics")
        result = check_recovered(target, parent)
    result["path"] = str(target)
    result["preview"] = render_preview(target, result, cache / "previews")
    publish(receipt, result)
    return result
