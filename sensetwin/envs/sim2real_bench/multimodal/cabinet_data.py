"""Partial D04 diagnostics. Keep optical failures outside the pilot completion path."""

import json
from pathlib import Path
import tempfile

import h5py
import numpy as np

from ..current import digest, read
from .fixture_data import InspectionDataset
from .geometry import CAMS


class CabinetDataset(InspectionDataset):
    """Force and depth inspection. The original two optical failures must remain visible."""

    def __init__(self, path):
        from .archive import CABINET_SCHEMA
        from sensetwin.learning.twin26.contracts import codec_for_robot_mode
        from sensetwin.learning.twin26.data_manifest import _decode_policy_actions

        self.path = Path(path)
        self.cameras = CAMS[0]
        self.pads = ()
        with h5py.File(path, "r") as h:
            meta = json.loads(h.attrs["manifest"])
            if (
                meta.get("schema") != CABINET_SCHEMA
                or meta["source"]["code"] != "D04"
                or meta.get("space") != "cabinet_diagnostic"
                or not meta.get("optical_failure")
                or meta["sim2real_contract"]["collection_split"] != "pilot"
            ):
                raise ValueError("Expected a D04 diagnostic")
            e = h["episode_0000"]
            s = e["observation.sensors"]
            self.n = len(e["timestamp"])
            codec = codec_for_robot_mode("franka_robotiq")
            x = e["native/state"][:]
            target = _decode_policy_actions(e["native/command"][:], x.shape[-1], codec)
            if (
                any(k.startswith("tactile") for k in s)
                or e["native/normal_load_N"].shape != (self.n, 2)
                or not np.array_equal(
                    codec.sim_state_to_policy_state(x).astype("f"), e["observation.state"][:]
                )
                or not np.array_equal(target.astype("f"), e["action"][:])
                or s["force:jaw_6d/values"].shape != (self.n, 6)
                or not np.isfinite(s["force:jaw_6d/values"][:]).all()
            ):
                raise ValueError("Invalid D04 diagnostic signals")


def cabinet_archive(folder, record, cache):
    from .archive import read_native, readback, write_shard
    from .pipeline import publish, instructions, validate_record
    from .preview import render_preview
    from ..sim26_registry import resolve_task
    from sensetwin.learning.twin26.data_manifest import DatasetContractError, require_current_dataset

    name = folder.name
    task = resolve_task("D04")
    failed = record["episodes"][name]
    if (
        record["stage"] != "incomplete"
        or record["code"] != "D04"
        or failed["loadable"] is not False
        or "outside the finite-element model range" not in failed["error"]
        or record["expert"].get("controller_pilot") is not None
    ):
        raise ValueError("Expected the original D04 optical failure")
    validate_record(task, record["expert"], record["case"])
    evidence = {}
    for filename in ("pilot.npz", "contact_stream.npz", "motion.npz", "scene.json", "result.json"):
        sha = digest(folder / filename)
        if sha != record["inventory"][f"D04/{name}/{filename}"]["sha256"]:
            raise ValueError("D04 diagnostic source changed")
        evidence[filename] = sha
    expected = dict(code="D04", case=record["case"], episode=name, evidence=evidence)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"D04-{name}.h5"
    receipt = path.with_suffix(".json")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp) / path.name
            data = read_native(folder, False)
            data["hashes"] = evidence
            write_shard(
                stage,
                task,
                record["expert"],
                data,
                episode=name,
                instruction=instructions("D04", folder),
                cabinet_failure=failed["error"],
            )
            del data
            status = readback(stage, expected=expected, cabinet_failure=failed["error"])
            publish(receipt, status)
            stage.replace(path)
    else:
        if not receipt.is_file() or digest(path) != read(receipt)["sha256"]:
            raise ValueError("Unverified D04 diagnostic")
        status = readback(path, expected=expected, cabinet_failure=failed["error"])
    try:
        require_current_dataset(path)
    except DatasetContractError:
        pass
    else:
        raise ValueError("D04 diagnostic admitted by training")
    status["preview"] = render_preview(path, status, cache / "previews")
    status["path"] = str(path)
    publish(receipt, status)
    return status
