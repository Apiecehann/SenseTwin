"""Inspect the local jaw dynamics used in tactile and insertion tasks without a joint-space codec."""

import json
from pathlib import Path

import h5py
import numpy as np
from .geometry import CAMS, pinhole
from .signals import SINGLE, DUAL
from .studio import FELT_SHA
from ..current import digest

FIXTURES = {"A03": 6, "T02": 6, "T03": 14, "O02": 6, "O05": 28}


def check_ticks(code, ticks, hz):
    expected = {"A03": 1200, "T02": 2000, "T03": 1200, "O02": 4000, "O05": 4000}[code]
    start = int(code in ("A03", "O02", "T03"))
    if (
        hz != expected
        or ticks.ndim != 1
        or len(ticks) < 2
        or ticks.dtype.kind not in "iu"
        or not np.array_equal(ticks, (np.arange(len(ticks)) + start) * expected // 30)
    ):
        raise ValueError("Fixture sampling must use the last completed tick at or before each decision")
    return (np.arange(len(ticks) - 1) + start) / 30.0


def read_fixture(source, path, code):
    with np.load(path, allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}
    hz = int(data["hz"])
    t = check_ticks(code, data["decision_ticks"], hz)
    n = len(t)
    if len(data["state"]) != n or not np.array_equal(
        data["motor_controls"][data["decision_ticks"][:-1]], data["target"]
    ):
        raise ValueError("Inconsistent fixture states and commands")
    dual = code == "O05"
    data.update(
        x=data["state"],
        action=data["target"],
        cameras=CAMS[int(dual)],
        K=np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in data["fov"]]),
        timing=np.broadcast_to(
            np.column_stack((t, t, t, np.ones(n)))[:, None, :], (n, 3 if dual else 2, 4)
        ).copy(),
        source="mujoco_jaw_fixture_pre_action",
        hashes={p.name: digest(p) for p in (source, path)},
        render=dict(
            backend="mujoco_egl",
            fidelity="jaw_fixture_collision_geometry",
            lab_surface_sha256=FELT_SHA,
            depth_samples=1,
            studio="lab_felt_v5_heightfield",
            native_hz=hz,
            virtual_wrist=True,
            whole_arm=False,
            lab_from_native=data["lab_from_native"].tolist(),
            max_age_s=float(np.max(t - data["decision_ticks"][:-1] / hz)),
            native_command=(
                "left and right pad XYZ motors in m, rotation motors separately at engagement"
                if code == "T02"
                else "two jaw XYZ m and quaternion wxyz in native coordinates"
            ),
            omitted_reset_ticks=int(data["decision_ticks"][0]),
            unpaired_tail_ticks=len(data["motor_controls"]) - int(data["decision_ticks"][-1]),
        ),
    )
    if code == "A03":
        from .tin_data import attach_tins

        attach_tins(data, source)
    if code == "O02":
        data["render"].update(
            native_command="negative and positive Y jaws, XYZ m in native coordinates",
            max_part_error=float(data["max_part_error"]),
        )
    if dual:
        data["render"].update(
            native_command="four finger XYZ m and quaternion wxyz, right then left",
            origin_s=float(data["origin_s"]),
            fixed_support="left",
        )
        data["fixed_support"] = "O05_left"
        data["audio_source"] = "O05_nominal_causal_modal_full_4kHz_sample_hold"
        data["hashes"].update({p.name: digest(p) for p in source.parent.glob("data/*-extra.npz")})
    return data


class InspectionDataset:
    """Lazy, single-decision inspection without the joint training codec."""

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        if not 0 <= index < self.n:
            raise IndexError(index)
        with h5py.File(self.path, "r") as h:
            e = h["episode_0000"]
            s = e["observation.sensors"]
            item = dict(
                state=e["observation.state"][index],
                actions=e["action"][index : index + 1],
                rgb=np.stack([e["observation.images." + k][index] for k in self.cameras]),
                depth_mm=np.stack([s["depth:" + k + "/values"][index] for k in self.cameras]),
                pointcloud=s["pointcloud_fused:workspace/values"][index],
                audio_mel=s["audio:mic/values"][index],
            )
            if self.pads:
                item["tactile"] = np.stack([s["tactile_raw:" + k + "/values"][index] for k in self.pads])
            elif "flow:jet" in s:
                item["flow_ml_s"] = s["flow:jet/values"][index]
            elif "force:beads" in s:
                item["bead_force_N"] = s["force:beads/values"][index]
            elif "force:tool" in s:
                item["tool_force_N"] = s["force:tool/values"][index]
            elif "normal_load_N" in e["native"]:
                item["normal_load_N"] = e["native/normal_load_N"][index]
                item["jaw_6d"] = s["force:jaw_6d/values"][index]
            else:
                item["button_force_N"] = s["force:button/values"][index]
            return item


class FixtureDataset(InspectionDataset):
    """A lazy inspection reader. Actions are native jaw commands, never arm angles."""

    def __init__(self, path):
        self.path = Path(path)
        with h5py.File(self.path, "r") as h:
            m = json.loads(h.attrs["manifest"])
            self.code = m["source"]["code"]
            if (
                self.code not in FIXTURES
                or m.get("space") != "jaw_fixture"
                or m["sim2real_contract"]["collection_split"] != "pilot"
            ):
                raise ValueError("Expected an isolated jaw fixture pilot")
            e = h["episode_0000"]
            ticks = e["native/decision_ticks"][:]
            ts = check_ticks(self.code, ticks, m["render"]["native_hz"])
            self.n = len(ts)
            if (
                not np.array_equal(ts, e["timestamp"][:])
                or not np.array_equal(e["native/motor_controls"][ticks[:-1]], e["native/command"][:])
                or not np.array_equal(e["native/command"][:].astype("f"), e["action"][:])
            ):
                raise ValueError("Broken fixture command alignment")
            if self.code == "A03":
                from .tin_data import validate_tins

                validate_tins(e)
            if self.code == "T02" and "rotation_controls" not in e["native"]:
                raise ValueError("T02 rotation controls are absent")

        self.cameras = CAMS[int(self.code == "O05")]
        self.pads = DUAL if self.code == "O05" else SINGLE
