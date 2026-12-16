"""Causal multirate O01 tool inspection. The native 100 Hz loop stays intact."""

import json
from pathlib import Path

import h5py
import numpy as np

from .fixture_data import InspectionDataset
from .geometry import CAMS, pinhole
from .signals import pre_action_mel
from .studio import FELT_SHA


def tool_clock(n):
    # Complete audio packets only. Require both history and a following target.
    i = np.arange(1, n * 30 // 100, dtype=np.int64)
    return i / 30, i * 2000 // 30, i * 100 // 30 - 1, (i * 100 + 29) // 30


def tool_observations(native):
    trace = native["trace"]
    n = len(trace)
    t, ticks, seen, future = tool_clock(n)
    state = native["observed"]
    controls = native["controls"]
    solver = native["solver"]
    pcm = native["pcm"]
    if (
        n < 30
        or trace.shape != (n, 11)
        or controls.shape != (n, 5)
        or not np.array_equal(native["ticks"], ticks)
        or not np.array_equal(native["obs_index"], seen)
        or not np.array_equal(native["action_index"], future)
        or solver.shape != (n * 20, 11)
        or not np.array_equal(solver[19::20].astype("f"), trace)
        or not np.isfinite(solver).all()
        or not np.array_equal(trace[:, [0, 10]], state)
        or pcm.dtype != np.dtype("<i2")
        or pcm.shape != (n * 480,)
        or native["force"].shape != (n, 1)
        or not np.isfinite(native["force"]).all()
        or not np.array_equal(native["actions"], controls[1:, :2])
    ):
        raise ValueError("O01 native clock, state or action mismatch")
    return t, state[seen], controls[future, :2], native["force"][seen]


def tool_wave(pcm):
    end = len(pcm) // 1600 * 1600
    wave = pcm[:end].astype("f") / 32768
    return wave[1600:], pre_action_mel(wave)[1:]


def read_tool(source, path, evidence):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    with np.load(source, allow_pickle=False) as z:
        native = {k: z[k] for k in ("trace", "controls", "pcm")}
    with np.load(source.parents[1] / "inputs" / source.name, allow_pickle=False) as z:
        native.update(observed=z["state"], force=z["force"], actions=z["actions"][:-1])
    native.update({k: data.pop(k) for k in ("ticks", "solver", "work")})
    _, _, native["obs_index"], native["action_index"] = tool_clock(len(native["trace"]))
    t, q, cmd, force = tool_observations(native)
    exposure = native["ticks"] / 2000
    wave, mel = tool_wave(native["pcm"])
    data.update(
        tool=native,
        state=q,
        x=q,
        action=cmd,
        target=cmd,
        tool_force=force,
        index=np.arange(len(t)),
        cameras=CAMS[0],
        timing=np.repeat(np.c_[exposure, exposure, t, np.ones(len(t))][:, None, :], 2, axis=1),
        K=np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in data["fov"]]),
        pcm=wave,
        mel=mel,
        audio_source="O01_native_continuous_PCM16",
        hashes=evidence,
        source="O01_verified_tool_replay",
        render=dict(
            backend="mujoco_egl",
            fidelity="O01_native_fixture_triangles",
            lab_surface_sha256=FELT_SHA,
            depth_samples=1,
            studio="lab_felt_v5_heightfield",
            native_hz=2000,
            control_hz_native=100,
            whole_arm=False,
            virtual_wrist=True,
            state="last completed 100 Hz feed mm, velocity mm/s and separate noisy axial force N",
            native_command="first command at or after the boundary: feed velocity mm/s and correction request",
            camera="tip-relative virtual mount +[50,-21,37] mm looking 6 mm below tip, world up Z",
            tactile="no solved optical pad contacts",
            timeline="RGB-D from last completed 2 kHz step. Mel uses PCM strictly before the 30 Hz boundary.",
            max_exposure_age_s=float(np.max(t - exposure)),
            max_state_age_s=float(np.max(t - (native["obs_index"] + 1) / 100)),
            max_command_wait_s=float(np.max(native["action_index"] / 100 - t)),
        ),
    )
    return data


class ToolDataset(InspectionDataset):
    """Read O01 at 30 Hz while checking the independent native clocks."""

    def __init__(self, path):
        self.path = Path(path)
        self.cameras = CAMS[0]
        self.pads = ()
        with h5py.File(self.path, "r") as h:
            meta = json.loads(h.attrs["manifest"])
            if (
                meta["source"]["code"] != "O01"
                or meta.get("space") != "tool_velocity"
                or meta["sim2real_contract"]["collection_split"] != "pilot"
            ):
                raise ValueError("Expected O01 tool inspection")
            e = h["episode_0000"]
            s = e["observation.sensors"]
            native = {k: v[:] for k, v in e["native/tool"].items()}
            t, state, action, force = tool_observations(native)
            self.n = len(t)
            wave, mel = tool_wave(native["pcm"])
            if (
                any(k.startswith("tactile") for k in s)
                or not np.array_equal(wave, s["audio:mic/waveform"][:])
                or not np.allclose(mel, s["audio:mic/values"][:], rtol=0, atol=1e-6)
                or not np.array_equal(t, e["timestamp"][:])
                or any(
                    not np.array_equal(s["depth:" + k + "/timing"][:, 0], native["ticks"] / 2000)
                    for k in self.cameras
                )
                or not np.array_equal(force, s["force:tool/values"][:])
                or not np.array_equal(state, e["native/state"][:])
                or not np.array_equal(state, e["observation.state"][:])
                or not np.array_equal(action, e["native/command"][:])
                or not np.array_equal(action, e["action"][:])
            ):
                raise ValueError("O01 sensor or command alignment mismatch")
