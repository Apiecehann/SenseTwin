"""A01 process inspection. A flow controller has no joint, pad or wrist data."""

import json
from pathlib import Path

import h5py
import numpy as np
from .fixture_data import InspectionDataset
from .geometry import FLOW_CAMS, pinhole
from .native_evidence import pcm16
from .signals import pre_action_mel
from .studio import FELT_SHA


def flow_observations(a):
    levels, air, packets, flags, pcm = [a[k] for k in ("levels", "parcels", "packets", "decisions", "pcm")]
    n = len(flags)
    if (
        flags.shape != (n, 2)
        or flags.dtype.kind != "b"
        or n < 1
        or not flags[-1, 1]
        or flags[:-1, 1].any()
        or (np.diff(flags[:, 0].astype(int)) < 0).any()
        or levels.shape != (len(a["sent_ml"]), 4)
        or not np.array_equal(packets, pcm[: n * 1600].reshape(n, 1600))
        or pcm.dtype != np.dtype("<i2")
        or len(pcm) != (len(levels) + 18) * 1600
        or n > len(levels)
        or not np.array_equal(levels[:, :2], np.c_[a["sent_ml"], a["received_ml"]])
        or not np.isfinite(levels).all()
        or np.any(levels < 0)
        or np.ptp(levels[:, 2] - levels[:, 1]) > 1e-9
        or np.any(levels[:, 3] > 0.091)
        or (np.diff(levels[:, :2], axis=0) < 0).any()
        or not np.allclose(
            np.diff(levels[:, :2], axis=0, prepend=np.zeros((1, 2))) * 30,
            np.c_[a["outlet_ml_s"], a["arrival_ml_s"]],
            rtol=0,
            atol=1e-8,
        )
    ):
        raise ValueError("A01 audio, volume or command mismatch")
    # Integrate the taper of the source cup to recover total volume from fluid height.
    height = levels[:, 3]
    base = 0.0413
    surface = base + (0.0388 - base) * height / 0.091
    volume = (np.pi * 1e6 / 3) * height * (base**2 + base * surface + surface**2)
    if not np.allclose(volume, levels[:, 2], rtol=0, atol=1e-9):
        raise ValueError("A01 fluid level mismatch")
    if (
        air.ndim != 2
        or air.shape[1] != 9
        or not np.isfinite(air).all()
        or (air[:, 0] % 1).any()
        or np.any(air[:, 0] < 0)
        or np.any(air[:, 0] >= len(levels))
        or np.any(air[:, 1] < 0)
        or np.any(air[:, 1] > (air[:, 0] + 1) / 30)
        or np.any(air[:, [2, 3, 7, 8]] <= 0)
        or not np.allclose(air[:, 2], np.pi * air[:, 8] ** 2 * air[:, 7] * 1e6, rtol=0, atol=1e-10)
        or not np.allclose(
            np.bincount(air[:, 0].astype(int), weights=air[:, 2], minlength=len(levels)),
            levels[:, 0] - levels[:, 1],
            rtol=0,
            atol=1e-9,
        )
    ):
        raise ValueError("A01 jet mass balance mismatch")
    age = (air[:, 0] + 1) / 30 - air[:, 1]
    if not np.allclose(
        air[:, 6], 0.157 - air[:, 3] * age - 4.905 * age**2, rtol=0, atol=1e-10
    ) or not np.allclose(air[:, 7], (air[:, 3] + 9.81 * age) / 240, rtol=0, atol=1e-10):
        raise ValueError("A01 falling jet position mismatch")
    flow = np.c_[a["outlet_ml_s"], a["arrival_ml_s"]][:n]
    return np.arange(1, n + 1) / 30, levels[:n], flags.astype("f"), flow


def read_jet(source, path, evidence):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in ("rgb", "depth_mm", "T", "fov")}
        native = {k: z[k] for k in ("levels", "parcels", "packets", "decisions")}
    with np.load(source, allow_pickle=False) as z:
        native.update({k: z[k] for k in z.files})
    native["pcm"] = pcm16(source.with_name("mic.wav"))
    t, state, action, flow = flow_observations(native)
    n = len(t)
    wave = native["pcm"].astype("f") / 32768
    data.update(
        jet=native,
        state=state,
        x=state,
        action=action,
        target=action,
        flow=flow,
        index=np.arange(n),
        cameras=FLOW_CAMS,
        timing=np.repeat(np.c_[t, t, t, np.ones(n)][:, None, :], 2, axis=1),
        K=np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in data["fov"]]),
        pcm=wave[1600 : (n + 1) * 1600],
        mel=pre_action_mel(wave)[1 : n + 1],
        audio_source="A01_native_continuous_PCM16",
        hashes=evidence,
        source="A01_verified_jet_replay",
        render=dict(
            backend="mujoco_egl",
            fidelity="A01_jet_parcels_and_tapered_vessel",
            lab_surface_sha256=FELT_SHA,
            depth_samples=1,
            studio="lab_felt_v5_heightfield",
            native_hz=240,
            whole_arm=False,
            virtual_wrist=False,
            robot=False,
            origin_m=[0.4, 0, 0],
            state="diagnostic only: sent, received, total volume mL and fluid height m",
            native_command="slow and cut from the original listener after consuming each packet",
            timeline="one row per actual listener push. Keep full trace and PCM including post-cut tail.",
            visualization="fixed second camera. Opaque liquid, equal-volume falling segments, no robot or pads",
        ),
    )
    return data


class FlowDataset(InspectionDataset):
    """Diagnostic process state never enters the audio-only controller."""

    def __init__(self, path):
        self.path = Path(path)
        self.cameras = FLOW_CAMS
        self.pads = ()
        with h5py.File(self.path, "r") as h:
            m = json.loads(h.attrs["manifest"])
            if (
                m["source"]["code"] != "A01"
                or m.get("space") != "flow_process"
                or m["sim2real_contract"]["collection_split"] != "pilot"
                or m["render"]["robot"] is not False
            ):
                raise ValueError("Expected the A01 diagnostic")
            e = h["episode_0000"]
            s = e["observation.sensors"]
            native = {k: v[:] for k, v in e["native/jet"].items()}
            ts, state, action, flow = flow_observations(native)
            pcm = native["pcm"].astype("f") / 32768
            n = self.n = len(ts)
            if (
                any(k.startswith(("force:", "tactile")) for k in s)
                or not np.array_equal(ts, e["timestamp"][:])
                or not np.array_equal(flow, s["flow:jet/values"][:])
                or not np.array_equal(state, e["native/state"][:])
                or not np.array_equal(action, e["native/command"][:])
                or not np.array_equal(state.astype("f"), e["observation.state"][:])
                or not np.array_equal(action, e["action"][:])
                or not np.array_equal(pcm[1600 : (n + 1) * 1600], s["audio:mic/waveform"][:])
                or not np.allclose(
                    pre_action_mel(pcm)[1 : n + 1], s["audio:mic/values"][:], rtol=0, atol=1e-6
                )
            ):
                raise ValueError("A01 process diagnostic changed")
