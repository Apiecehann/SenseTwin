"""Height of the actual 40-sided A03 tin above each opposing jaw at the contact solve."""

import numpy as np

a = np.arange(40) * np.pi / 20
NORMALS = np.vstack((np.c_[np.cos(a), np.sin(a), np.zeros(40)], [0, 0, 1], [0, 0, -1]))
BOUND_MM = np.r_[np.full(40, 27.5), 46.0, 46.0]


def tin_gap(xy, surface):
    """Intersect inward, parallel normal rays with all convex prism half spaces."""
    side = surface[1]
    center = surface[3:6]
    R = surface[6:].reshape(3, 3)
    if (
        side not in (0, 1)
        or not np.allclose(R.T @ R, np.eye(3), atol=1e-7)
        or not np.isclose(np.linalg.det(R), 1.0)
        or not np.isfinite(center).all()
    ):
        raise ValueError("Invalid A03 contact pose")
    # The jaw has x to the right and local z down. Its compressive normal points toward the tin.
    normals = NORMALS @ R.T
    direction = normals[:, 1] * (-1 if side == 0 else 1)
    origin = np.c_[xy[:, 0], np.zeros(len(xy)), -xy[:, 1]]
    slack = BOUND_MM - (origin - center) @ normals.T
    lower = direction < -1e-10
    upper = direction > 1e-10
    entry = np.max(slack[:, lower] / direction[lower], axis=1)
    exit_ = np.min(slack[:, upper] / direction[upper], axis=1)
    # Require overlap across the full sensor surface. Never extrapolate from contact points.
    if (entry > exit_).any() or (slack[:, ~(lower | upper)] < 0).any() or np.any(entry < 0):
        raise ValueError("Tin does not cover the active sensor")
    return entry - entry.min()


def surface_index(surfaces, contacts):
    keys = surfaces[:, :2]
    index = {(int(row[0]), int(row[1])): row for row in surfaces}
    if (
        surfaces.shape != (len(index), 15)
        or not np.isfinite(surfaces).all()
        or np.any(keys % 1)
        or not np.isin(surfaces[:, 2], [0, 1, 2]).all()
        or set(index) != {tuple(k) for k in contacts[:, :2]}
    ):
        raise ValueError("Expected one contacting tin per loaded pad and frame")
    return index


def attach_tins(data, source):
    import json
    from .native_evidence import pcm16, decision_windows

    row = json.loads(source.with_suffix(".json").read_text())
    pcm = pcm16(source.with_name("mic.wav"))
    with np.load(source, allow_pickle=False) as z:
        clips = decision_windows("A03", row, pcm, {"trial/raw": z["raw"], "trial/fed": z["fed"]})
        if not np.array_equal(data["full_pose"][:, 6:].reshape(-1, 3, 7), z["tins"]):
            raise ValueError("A03 tin motion mismatch")
        data["tins"] = dict(
            pcm=pcm,
            listening_samples=clips,
            fed=z["fed"],
            path=z["path"],
            contact_flags=z["contacts"],
            surfaces=data["surfaces"],
            full_pose=data["full_pose"],
            ik=data["ik"],
        )
    data["surface_index"] = surface_index(data["surfaces"], data["contacts"])
    data["pcm"] = pcm[1600:].astype("f") / 32768.0
    data["audio_source"] = "A03_native_continuous_PCM16"
    data["render"].update(
        native_command="negative then positive Y jaw XYZ m, first 1200 Hz setpoint after each decision",
        contact_model="40-sided tin, apothem 27.5 mm and half height 46 mm, normal rays in each jaw frame",
        wrist="A03 motion.arm_track offline IK, Panda flange mount, local collision geometry only",
        timeline="jaw and tin state after every 40th solve, audio before that boundary, contact on the last completed tick",
    )


def validate_tins(e):
    from .signals import pre_action_mel

    d = e["native/tins"]
    pcm = d["pcm"][:]
    n = len(e["action"])
    spans = d["listening_samples"][:]
    fed = d["fed"][:]
    flags = d["contact_flags"][:]
    rows = e["native/contact_rows"][:]
    surfaces = surface_index(d["surfaces"][:], rows)
    mic = e["observation.sensors/audio:mic"]
    if (
        pcm.shape != ((n + 1) * 1600,)
        or pcm.dtype != np.dtype("<i2")
        or fed.shape != (3, 72000)
        or spans.shape != (3, 3)
        or any(
            not (0 <= a < b <= t <= len(pcm) and np.array_equal(pcm[a:b], x))
            for (a, b, t), x in zip(spans, fed)
        )
        or not np.array_equal(mic["waveform"][:], pcm[1600:].astype("f") / 32768.0)
        or not np.allclose(mic["values"][:], pre_action_mel(pcm.astype("f") / 32768.0)[1:], rtol=0, atol=1e-6)
        or not np.array_equal(d["full_pose"][:-1, :6], e["native/state"][:])
        or not np.array_equal(e["native/state"][:].astype("f"), e["observation.state"][:])
        or d["ik"].shape != (n + 1, 7)
        or not np.isfinite(d["ik"][:]).all()
        or flags.shape != (n + 1, 3, 3)
        or any(not flags[i, int(v[2]), 2 - side] for (i, side), v in surfaces.items())
    ):
        raise ValueError("A03 contact, control or listening mismatch")
    path = d["path"][:]
    expected = np.tile(path[:, :3], (1, 2))
    expected[:, 1] -= 0.005 + path[:, 3] / 2
    expected[:, 4] += 0.005 + path[:, 3] / 2
    if not np.array_equal(expected, e["native/motor_controls"][39::40]):
        raise ValueError("A03 jaw command history mismatch")
