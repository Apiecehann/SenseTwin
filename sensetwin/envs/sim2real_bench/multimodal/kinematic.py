"""A05 inspection only. The left pick is prescribed and has no solved finger loads."""

import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from .fixture_data import InspectionDataset
from .geometry import CAMS, pinhole
from .native_evidence import pcm16, decision_windows
from .signals import DUAL, organize, pre_action_mel
from .studio import FELT_SHA

PAD_IDS = (2, 3)


def commands(track, pick):
    """Next prescribed pick pose in world and right tool controls in the original task frame."""
    quat = Rotation.from_matrix(pick[2:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
    return np.c_[pick[2:, :3, 3], quat, track[2:, 3:]]


def contacts(substeps, track):
    if (
        substeps.ndim != 2
        or substeps.shape[1] != 5
        or not len(substeps)
        or not np.isfinite(substeps).all()
        or (substeps[:, 0] % 1).any()
        or np.any(np.diff(substeps[:, 0]) < 0)
        or not np.isin(substeps[:, 1], PAD_IDS).all()
        or np.any(substeps[:, 4] <= 0)
    ):
        raise ValueError("Invalid A05 right-pad substep")
    rows = substeps.copy()
    rows[:, 0] //= 24
    rows[:, 4] /= 24
    _, loads, rejected = organize(rows, len(track), True)
    if rejected or not np.allclose(loads[:, PAD_IDS], track[:, 1:3], rtol=0, atol=1e-12):
        raise ValueError("Substep loads differ from the original peg solver")
    rows = rows[(rows[:, 0] >= 1) & (rows[:, 0] < len(track) - 1)]
    rows[:, 0] -= 1
    return rows


def tuning_observations(native):
    track, pick, q, pcm = [native[k] for k in ("track", "pick", "q", "pcm")]
    if (
        track.shape != (660, 9)
        or pick.shape != (660, 4, 4)
        or q.shape != (660, 16)
        or pcm.shape != (660 * 1600,)
        or pcm.dtype != np.dtype("<i2")
        or not np.array_equal(track[:, 7:], q[:, 14:])
    ):
        raise ValueError("Unexpected tuning trace")
    windows = native["listening_samples"]
    fed = native["fed"]
    if (
        windows.shape != (4, 3)
        or fed.shape != (4, 19200)
        or any(
            not (0 <= a < b == end < len(pcm) and np.array_equal(pcm[a:b], samples))
            for (a, b, end), samples in zip(windows, fed)
        )
    ):
        raise ValueError("A05 listening history mismatch")
    ts = np.arange(1, len(track) - 1) / 30
    return ts, q[1:-1], commands(track, pick), contacts(native["substeps"], track)


def tuning_mel(pcm16_full):
    # Preserve the first packet as real acoustic history for the first action.
    return pre_action_mel(pcm16_full.astype("f") / 32768)[1:-1]


def read_tuning(source, path, evidence):
    with np.load(source, allow_pickle=False) as z:
        native = {k: z[k] for k in z.files}
    with np.load(path, allow_pickle=False) as z:
        rgb, depth, T, fov, native["substeps"] = [z[k] for k in ("rgb", "depth", "pose", "fov", "substeps")]
    meta = json.loads(source.with_suffix(".json").read_text())
    if meta["passed"] is not True or not np.array_equal(native["pcm"], pcm16(source.with_suffix(".wav"))):
        raise ValueError("Invalid native tuning verdict or WAV")
    native["listening_samples"] = decision_windows("A05", meta, native["pcm"], {"trial/fed": native["fed"]})
    ts, q, cmd, rows = tuning_observations(native)
    times = np.c_[ts, ts, ts, np.ones(len(ts))]
    return dict(
        state=q,
        x=q,
        action=cmd,
        target=cmd,
        contacts=rows,
        tuning=native,
        index=np.arange(len(ts)),
        rgb=rgb,
        depth_mm=depth,
        T=T,
        cameras=CAMS[1],
        timing=np.repeat(times[:, None, :], 3, axis=1),
        K=np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in fov]),
        pcm=native["pcm"][1600:-1600].astype("f") / 32768,
        audio_source="A05_native_PCM16",
        hashes=evidence,
        source="A05_verified_kinematic_replay",
        render=dict(
            backend="mujoco_egl",
            fidelity="dual_PiPER_offline_IK_and_local_peg_dynamics",
            lab_surface_sha256=FELT_SHA,
            depth_samples=1,
            studio="lab_felt_v5_heightfield",
            native_hz=720,
            whole_arm=False,
            state="offline IK at i, left then right, each 6 radians and 2 jaw metres",
            native_command="i+1: world pick XYZ m + wxyz, native right delta XYZ m + roll rad + jaw openings m",
            pad_ids=list(PAD_IDS),
            tactile="mean normal traction over 24 substeps, no solved left pick contacts",
            timeline="i = 1..658, sensor state after native step i, audio strictly before i/30, command i+1",
        ),
    )


class KinematicDataset(InspectionDataset):
    """Check every control boundary, raw force sample and exact listening window."""

    def __init__(self, path):
        self.path = Path(path)
        self.cameras = CAMS[1]
        self.pads = DUAL[2:]
        with h5py.File(self.path, "r") as h:
            meta = json.loads(h.attrs["manifest"])
            if (
                meta["source"]["code"] != "A05"
                or meta.get("space") != "prescribed_tool"
                or meta["sim2real_contract"]["collection_split"] != "pilot"
                or meta["render"]["pad_ids"] != list(PAD_IDS)
            ):
                raise ValueError("Expected A05 partial pilot")
            e = h["episode_0000"]
            sensors = e["observation.sensors"]
            native = {k: v[:] for k, v in e["native/tuning"].items()}
            ts, state, action, rows = tuning_observations(native)
            self.n = len(ts)
            if (
                set(k.split(":")[1] for k in sensors if k.startswith("tactile_raw:")) != set(self.pads)
                or not np.array_equal(
                    sensors["audio:mic/waveform"][:], native["pcm"][1600:-1600].astype("f") / 32768
                )
                or not np.allclose(
                    sensors["audio:mic/values"][:], tuning_mel(native["pcm"]), rtol=0, atol=1e-6
                )
                or not np.array_equal(ts, e["timestamp"][:])
                or not np.array_equal(state, e["native/state"][:])
                or not np.array_equal(action, e["native/command"][:])
                or not np.array_equal(rows, e["native/contact_rows"][:])
                or not np.array_equal(state.astype("f"), e["observation.state"][:])
                or not np.array_equal(action.astype("f"), e["action"][:])
            ):
                raise ValueError("A05 sensor or command alignment mismatch")
