"""Time and force semantics for the local rigid-grasp A02 process."""

import json
from pathlib import Path

import h5py
import numpy as np
from .fixture_data import InspectionDataset
from .geometry import CAMS, pinhole
from .native_evidence import pcm16
from .signals import pre_action_mel
from .studio import FELT_SHA


def bead_observations(a):
    f = a["frames"]
    ticks = a["ticks"]
    seq = a["series"]
    forces = a["forces"]
    n = len(f) // 2
    idx = np.arange(1, n)
    motion = (idx * 2000 + 29) // 30
    if (
        f.shape != (2 * n, 21)
        or seq.ndim != 2
        or seq.shape[1] != 24
        or forces.shape != (len(seq), 2)
        or not np.isfinite(seq).all()
        or not np.isfinite(forces).all()
        or (forces < 0).any()
        or not (forces.sum(axis=0) > 0).all()
        or a["pcm"].shape != (n * 1600,)
        or a["pcm"].dtype != np.dtype("<i2")
        or a["joints"].shape != (n, 7)
        or a["gap"].shape != (n,)
        or not np.array_equal(ticks, np.arange(n) * 2000 // 30)
        or not np.array_equal(a["command_tick"], motion)
        or not np.array_equal(seq[np.rint(np.arange(len(f)) * 2000 / 60).astype(int), :21], f)
    ):
        raise ValueError("Inconsistent A02 60 Hz trajectory, contacts or command clock")
    mean = np.stack([forces[a:b].mean(0) for a, b in zip(ticks, ticks[1:])])
    state = np.c_[a["joints"][1:], a["gap"][1:]]
    return idx / 30, state, seq[motion, 21:], mean


def read_beads(source, path, evidence):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in ("rgb", "depth_mm", "T", "fov")}
        native = {k: z[k] for k in ("series", "forces", "ticks", "joints", "gap")}
    with np.load(source, allow_pickle=False) as z:
        native.update(frames=z["frames"], pcm=z["pcm"])
    if not np.array_equal(native["pcm"], pcm16(source.with_name("mic.wav"))):
        raise ValueError("A02 trial and WAV disagree")
    native["command_tick"] = (np.arange(1, len(native["ticks"])) * 2000 + 29) // 30
    t, q, cmd, force = bead_observations(native)
    exposure = native["ticks"][1:] / 2000
    report = json.loads(source.with_suffix(".json").read_text())["report"]
    data.update(
        beads=native,
        state=q,
        x=q,
        action=cmd,
        target=cmd,
        bead_force=force,
        index=np.arange(len(t)),
        cameras=CAMS[0],
        timing=np.repeat(np.c_[exposure, exposure, t, np.ones(len(t))][:, None, :], 2, axis=1),
        K=np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in data["fov"]]),
        pcm=native["pcm"][1600:].astype("f") / 32768,
        audio_source="A02_native_continuous_PCM16",
        hashes=evidence,
        source="A02_verified_bead_replay",
        render=dict(
            backend="mujoco_egl",
            fidelity="A02_solver_with_rigid_grasp_offline_IK",
            wrist_mount="panda_side_negative_x_90mm",
            lab_surface_sha256=FELT_SHA,
            depth_samples=1,
            studio="lab_felt_v5_heightfield",
            native_hz=2000,
            whole_arm=False,
            virtual_wrist=True,
            state="Panda offline IK 7 radians with prescribed gap in m, separate from bottle drive",
            native_command="prescribed across/up speeds (m/s) and tilt rate (rad/s) at or just after decision",
            tactile="rigid grasp, no solved pads. Mean bead contact force on cup and bottle in N",
            timeline="last completed solver step, 30 Hz pre-action PCM, archive full 60 Hz source independently",
            target_beads=report["target"],
            decisions=report["decisions"],
            max_exposure_age_s=float(np.max(t - exposure)),
        ),
    )
    return data


class BeadDataset(InspectionDataset):
    """Inspect simulated bead loads. No optical pad signal is available."""

    def __init__(self, path):
        self.path = Path(path)
        self.cameras = CAMS[0]
        self.pads = ()
        with h5py.File(self.path, "r") as h:
            m = json.loads(h.attrs["manifest"])
            if (
                m["source"]["code"] != "A02"
                or m.get("space") != "bottle_velocity"
                or m["sim2real_contract"]["collection_split"] != "pilot"
            ):
                raise ValueError("Expected an A02 inspection shard")
            e = h["episode_0000"]
            s = e["observation.sensors"]
            a = {k: v[:] for k, v in e["native/beads"].items()}
            t, state, action, force = bead_observations(a)
            pcm = a["pcm"].astype("f") / 32768
            self.n = len(t)
            if (
                any(k.startswith("tactile") for k in s)
                or not np.array_equal(pcm[1600:], s["audio:mic/waveform"][:])
                or not np.allclose(pre_action_mel(pcm)[1:], s["audio:mic/values"][:], rtol=0, atol=1e-6)
                or not np.array_equal(t, e["timestamp"][:])
                or any(
                    not np.array_equal(s["depth:" + k + "/timing"][:, 0], a["ticks"][1:] / 2000)
                    for k in self.cameras
                )
                or not np.array_equal(force, s["force:beads/values"][:])
                or not np.array_equal(state, e["native/state"][:])
                or not np.array_equal(action, e["native/command"][:])
                or not np.array_equal(state.astype("f"), e["observation.state"][:])
                or not np.array_equal(action.astype("f"), e["action"][:])
            ):
                raise ValueError("A02 jaw, drive or contact history mismatch")
