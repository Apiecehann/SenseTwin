"""Inspect the A04 current listener. The separate previous history remains in native evidence."""

from pathlib import Path
import json

import h5py
import numpy as np

from .fixture_data import InspectionDataset
from .geometry import CAMS, pinhole
from .kinematic import tuning_mel
from .native_evidence import pcm16
from .studio import FELT_SHA


def mill_observations(native):
    button = native["button"]
    joints = native["joints"]
    clearance = native["clearance_mm"]
    pcm = native["pcm"]
    cmd = int(native["release_frame"][0])
    n = len(button)
    # Original mill-v2 switch, controller delay and population-balance clock.
    if (
        cmd < 72
        or cmd + 96 != n
        or button.shape != (n, 4)
        or joints.shape != (n, 7)
        or not np.isfinite(button).all()
        or not np.isfinite(joints).all()
        or not np.array_equal(button[:, 3], (np.arange(n) >= 72) & (np.arange(n) < cmd + 8))
        or not (button[72 : cmd + 8, 2] > 0).all()
        or (button[:, 2] < 0).any()
        or not np.allclose(button[cmd : cmd + 3, 0], button[cmd, 0], atol=0, rtol=0)
        or button[cmd + 3, 0] >= button[cmd, 0]
        or button[-1, 1] >= 0.001
        or pcm.shape != (n * 1600,)
        or pcm.dtype != np.dtype("<i2")
        or native["state"].shape != (4 * (n - 72) + 1, 5)
    ):
        raise ValueError("Unexpected A04 press, timing or release")
    if clearance.shape != (n - 2,) or not np.isfinite(clearance).all() or np.min(clearance) <= 0:
        raise ValueError("Invalid button to pad clearance")
    ts = np.arange(1, n - 1) / 30
    q = np.c_[joints[1:-1], np.full(n - 2, 0.017)]
    return ts, q, button[2:, :1] * 0.001, button[1:-1, 2:3]


def read_mill(source, path, evidence):
    row = json.loads(source.with_name("episode.json").read_text())
    for label in ("previous", "current"):
        with np.load(source.with_name(label + ".npz"), allow_pickle=False) as z:
            if not np.array_equal(pcm16(source.with_name(label + "-full.wav")), z["pcm"]):
                raise ValueError(f"Incorrect {label} waveform")
    with np.load(source, allow_pickle=False) as z:
        native = {k: z[k] for k in z.files}
    native["release_frame"] = np.array([row["current"]["command"]])
    with np.load(path, allow_pickle=False) as z:
        rgb, depth, T, fov, native["joints"], native["clearance_mm"] = [
            z[k] for k in ("rgb", "depth", "pose", "fov", "joints", "clearance_mm")
        ]
    ts, q, cmd, force = mill_observations(native)
    times = np.c_[ts, ts, ts, np.ones(len(ts))]
    return dict(
        state=q,
        x=q,
        action=cmd,
        target=cmd,
        mill=native,
        button_force=force,
        index=np.arange(len(ts)),
        rgb=rgb,
        depth_mm=depth,
        T=T,
        cameras=CAMS[0],
        timing=np.repeat(times[:, None, :], 2, axis=1),
        K=np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in fov]),
        pcm=native["pcm"][1600:-1600].astype("f") / 32768,
        audio_source="A04_current_full_PCM16",
        hashes=evidence,
        source="A04_verified_kinematic_replay",
        render=dict(
            backend="mujoco_egl",
            fidelity="mill_v2_shell_no_display_beans_Panda_offline_IK",
            lab_surface_sha256=FELT_SHA,
            depth_samples=1,
            studio="lab_felt_v5_heightfield",
            native_hz=1200,
            drive_hz=120,
            whole_arm=False,
            virtual_wrist=True,
            state="offline IK at i, 7 radians and 17 mm grip in metres",
            native_command="prescribed fingertip depression in metres at i+1",
            tactile="unavailable, simulated total button force only",
            min_pad_clearance_mm=float(native["clearance_mm"].min()),
            release_frame=int(native["release_frame"][0]),
            timeline="current listener, i=1..end-2, PCM before i/30, command i+1",
        ),
    )


class MillDataset(InspectionDataset):
    """Two-camera kinematic readback, with force at the button only."""

    def __init__(self, path):
        self.path = Path(path)
        self.cameras = CAMS[0]
        self.pads = ()
        with h5py.File(self.path, "r") as h:
            m = json.loads(h.attrs["manifest"])
            if (
                m["source"]["code"] != "A04"
                or m.get("space") != "button_displacement"
                or m["sim2real_contract"]["collection_split"] != "pilot"
            ):
                raise ValueError("Expected A04 inspection shard")
            e = h["episode_0000"]
            sensors = e["observation.sensors"]
            native = {k: v[:] for k, v in e["native/mill"].items()}
            ts, state, action, force = mill_observations(native)
            self.n = len(ts)
            if (
                any(k.startswith("tactile") for k in sensors)
                or not np.array_equal(
                    sensors["audio:mic/waveform"][:], native["pcm"][1600:-1600].astype("f") / 32768
                )
                or not np.allclose(
                    sensors["audio:mic/values"][:], tuning_mel(native["pcm"]), rtol=0, atol=1e-6
                )
                or not np.array_equal(ts, e["timestamp"][:])
                or not np.array_equal(force, sensors["force:button/values"][:])
                or not np.array_equal(state, e["native/state"][:])
                or not np.array_equal(action, e["native/command"][:])
                or not np.array_equal(state.astype("f"), e["observation.state"][:])
                or not np.array_equal(action.astype("f"), e["action"][:])
            ):
                raise ValueError("A04 alignment mismatch")
