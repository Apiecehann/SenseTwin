"""D01 contact geometry and acoustic excitation from solved 240 Hz samples.

One 30 Hz observation integrates the preceding eight solves, including the
initial advance. Every raw solve, including short unloads, remains accessible.
"""

from pathlib import Path
import hashlib
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .signals import MATERIALS, SINGLE, pre_action_mel, organize

HZ = 240
SUB = 8
SAMPLES = 200
AUDIO = "D01_solved_pair_impact_240Hz"
PROFILE = "D01_cube_240Hz_v1"
# Match the 24 vertices of the 40 mm chamfered USD collision mesh.
# The half-space bounds in mm are 20 on a face, 39.2 across two
# axes and 58.4 across three axes.
PLANES = np.indices((3, 3, 3)).reshape(3, -1).T - 1
PLANES = PLANES[PLANES.any(1)].astype(float)
LIMIT = 20 * np.abs(PLANES).sum(1) - 0.8 * (np.abs(PLANES).sum(1) - 1)
CENTER = np.array([0.0, -6.6, 21.5])
PAIR_NAMES = (
    "left_base",
    "left_mid",
    "left_top",
    "right_base",
    "right_mid",
    "right_top",
    "table_base",
    "table_mid",
    "table_top",
    "base_mid",
    "base_top",
    "mid_top",
)


def cube_gap(xy, surface):
    """Intersect rays along local -Y from the gel with the actual block surface."""
    center, axes = surface
    points = center + xy @ axes[:, [0, 2]].T
    slope = -PLANES @ axes[:, 1]
    lo, hi = slope < -1e-9, slope > 1e-9
    bound = LIMIT[:, None] - PLANES @ points.T
    enter = (bound[lo] / slope[lo, None]).max(0)
    leave = (bound[hi] / slope[hi, None]).min(0)
    hit = (enter <= leave) & (bound[~(lo | hi)] >= -1e-8).all(0)
    if not hit.any():
        raise ValueError("D01 loaded pad misses the actual cube")
    return np.where(hit, enter - enter[hit].min(), np.inf)


def shape_ids(labels):
    def lookup(suffix):
        match = [i for i, label in enumerate(labels) if label.endswith(suffix)]
        if len(match) != 1:
            raise ValueError("D01 missing or ambiguous shape " + suffix)
        return match[0]

    pads = np.array([[lookup(f"/{side}_pad/{side}_pad{i}") for i in (1, 2)] for side in ("left", "right")])
    table = lookup("/Table/geometry/mesh")
    blocks = [lookup(f"/Block{key}/Collision/chamfered_cube") for key in ("Base", "Mid", "Top")]
    return pads, table, np.array(blocks)


def validate(a, n):
    total = (n + 1) * SUB
    k = len(a["body"])
    bodies = len(a["mass"])
    for key, shape in dict(
        contacts=(len(a["contacts"]), 16),
        pose=(total, bodies, 7),
        velocity=(total, bodies, 6),
        body=(k,),
        local=(k, 7),
        sizes=(k, 3),
        mass=(bodies,),
        decision_ticks=(n,),
    ).items():
        if a[key].shape != shape or not np.isfinite(a[key]).all():
            raise ValueError("D01 invalid " + key)
    c = a["contacts"]
    if (
        not np.array_equal(a["decision_ticks"], np.arange(n) * SUB + 7)
        or a["hz"] != HZ
        or a["body"].dtype.kind not in "iu"
        or (a["body"] >= bodies).any()
        or (c[:, :3] < 0).any()
        or (c[:, :3] % 1).any()
        or (c[:, 1:3] >= k).any()
        or (c[:, 0] >= total).any()
        or (np.diff(c[:, 0]) < 0).any()
        or (c[:, 15] < 0).any()
        or not np.allclose(c[:, 15], abs((c[:, 9:12] * c[:, 12:15]).sum(1)), rtol=1e-6, atol=1.0e-7)
    ):
        raise ValueError("D01 invalid contact stream or alignment")


def channels(a, labels):
    pads, table, cubes = shape_ids(labels)
    b = a["body"]
    if (
        len(labels) != len(b)
        or not np.array_equal(b[pads[:, 0]], b[pads[:, 1]])
        or (b[pads] < 0).any()
        or (b[cubes] < 0).any()
        or not np.allclose(a["local"][pads, :3] * 1000, [[0, -2.6, 28.125], [0, -2.6, 9.375]], atol=1e-4)
        or not np.allclose(a["sizes"][pads] * 1000, [11, 4, 9.375], atol=1e-4)
        or not np.allclose(a["local"][cubes], [0, 0, 0.02, 0, 0, 0, 1], atol=1e-6)
        or not np.allclose(a["mass"][b[cubes]], 0.045, atol=1e-6)
    ):
        raise ValueError("D01 changed assembly or cube")
    c = a["contacts"]
    c = c[c[:, 15] > 0]
    face = np.full(len(b), -1)
    face[pads[0]] = 0
    face[pads[1]] = 1
    face[table] = 2
    face[cubes] = [3, 4, 5]
    x, y = face[c[:, 1:3].astype(int)].T
    if (x < 0).any() or (y < 3).any() or (x >= y).any():
        raise ValueError("D01 unexpected loaded pair")
    pair = np.where(x < 3, 3 * x + y - 3, np.where(x == 3, y + 5, 11))
    return c, pair, x, cubes


def read_surface(a, labels):
    """Match each loaded pad to the block it touches at this solver tick."""
    c, _, side, cubes = channels(a, labels)
    n = len(a["decision_ticks"]) * SUB
    active = (side < 2) & (c[:, 0] < n)
    rows = c[active]
    ticks = rows[:, 0].astype(int)
    sides = side[active]
    frames = ticks
    out = np.c_[
        frames,
        sides,
        rows[:, 3].astype(float) * 1000,
        rows[:, 5].astype(float) * 1000 - CENTER[2],
        rows[:, -1].astype(float),
    ]
    if organize(out, n, False)[2]:
        raise ValueError("D01 contact outside pad")
    surfaces = {}
    key = frames * 2 + sides
    unique, first, idx = np.unique(key, return_index=True, return_inverse=True)
    if not np.array_equal(rows[first[idx], 2], rows[:, 2]):
        raise ValueError("D01 simultaneous blocks on one pad")
    for row in first:
        i, j = frames[row], sides[row]
        k, g, h = rows[row, :3].astype(int)
        finger, block = a["pose"][k, a["body"][[g, h]]].astype(float)
        A, B = Rotation.from_quat([finger[3:], block[3:]]).as_matrix()
        axes = B.T @ A
        center = B.T @ ((finger[:3] - block[:3]) * 1000) + axes @ CENTER - a["local"][h, :3] * 1000.0
        surfaces[i, j] = center, axes
    return out, surfaces


def acoustic_driver(a, labels):
    """Aggregate solver rows per physical pair before detecting contact.
    Estimate approach speed at the actual local contact points from two
    completed poses before the impulse. This includes object rotation.
    """
    c, pairs, _, cubes = channels(a, labels)
    b = a["body"]
    nt = len(a["pose"])
    force = np.zeros((nt, len(PAIR_NAMES)))
    speed_sum = np.zeros_like(force)
    k, g, h = c[:, :3].astype(int).T
    np.add.at(force, (k, pairs), c[:, -1])

    def at(geoms, local, lag):
        pose = a["pose"][np.maximum(0, k - lag), b[geoms]]
        return pose[:, :3] + Rotation.from_quat(pose[:, 3:]).apply(local)

    diff = at(g, c[:, 3:6], 1) - at(g, c[:, 3:6], 2) - at(h, c[:, 6:9], 1) + at(h, c[:, 6:9], 2)
    speed = np.maximum(0, (diff * c[:, 9:12]).sum(1) * HZ)
    np.add.at(speed_sum, (k, pairs), c[:, -1] * speed)
    velocity = np.divide(speed_sum, force, out=np.zeros_like(force), where=force > 0)
    # At a pad or table approximate the counterbody as supported. At two
    # cubes use the reduced mass. This is an impact model, not measured SPL.
    mass = a["mass"][b[cubes]].astype(float)
    reduced = np.r_[np.tile(mass, 3), [1 / (1 / mass[i] + 1 / mass[j]) for i, j in ((0, 1), (0, 2), (1, 2))]]
    return np.stack([force, velocity, np.broadcast_to(reduced, force.shape)], axis=2)


def impact_energy(driver):
    """A rising load in a sustained grasp is not a new collision.

    Re-arm a pair after an entire control period with no normal impulse.
    Keep pre-roll as history. Do not excite already resting contacts.
    """
    if (
        driver.ndim != 3
        or driver.shape[1:] != (len(PAIR_NAMES), 3)
        or len(driver) % SUB
        or len(driver) < 16
        or not np.isfinite(driver).all()
        or (driver < 0).any()
    ):
        raise ValueError("D01 invalid contact driver")
    load, speed, mass = driver.transpose(2, 0, 1)
    active = load > 0
    prior = np.lib.stride_tricks.sliding_window_view(active[:-1], SUB, axis=0).any(-1)
    onset = active[SUB:] & ~prior
    available = 0.5 * mass * speed**2
    work = load * speed / HZ
    return np.where(onset, np.minimum(available, work)[SUB:], 0.0)


def synthesize(driver):
    """Each tick ending at time t may excite only samples at or after t."""
    energy = impact_energy(driver)
    root = Path(os.environ["WORLDSONUS_ROOT"]).resolve(strict=True)
    sys.path.insert(0, str(root))
    try:
        from worldsonus.physical_synthesis import PhysicalSynthesizer, SynthesisConfig, SR
    finally:
        sys.path.pop(0)
    if SR != HZ * SAMPLES:
        raise ValueError("D01 unsupported acoustic clock")
    config = SynthesisConfig(material=MATERIALS["D01"], mechanism="impact")
    voice = PhysicalSynthesizer(Path(os.environ["PHYSICAL_MAPPER_ROOT"]), config)
    pulse = np.zeros(len(energy) * SAMPLES)
    pulse[SAMPLES::SAMPLES] = energy[:-1].sum(axis=1)
    try:
        wave = voice.push(pulse, np.zeros((len(pulse), 4)))
        if voice.overdrive_samples:
            raise ValueError("D01 overloaded sound")
        return wave.astype("f")
    finally:
        voice.close()


def integrate(rows, values):
    """Present exposure-mean forces to the existing 30 Hz interface."""
    averaged = rows.copy()
    averaged[:, 0] //= SUB
    averaged[:, 4] /= SUB
    return averaged, dict(samples=rows, surfaces=values)


def expose(window, n, side, device):
    """Render at 240 Hz in bounded batches. A single box exposure ends
    at each decision. Even an unloaded substep contributes its true reference.
    """
    from .signals import xense_frames

    rows = window["samples"]
    frames = []
    depths = []
    for start in range(0, n * SUB, 400):
        size = min(400, n * SUB - start)
        batch = rows[(rows[:, 1] == side) & (rows[:, 0] >= start) & (rows[:, 0] < start + size)].copy()
        batch[:, 0] -= start
        surfaces = {
            (k - start, j): v
            for (k, j), v in window["surfaces"].items()
            if j == side and start <= k < start + size
        }
        image, reference, peak = xense_frames(
            batch, size, side, device, surfaces=surfaces, gap_model=cube_gap
        )
        frames.append(np.rint(image.reshape(-1, SUB, 224, 224, 3).mean(1)).astype("u1"))
        depths.append(peak.reshape(-1, SUB).max(1))
    return np.concatenate(frames), reference, np.concatenate(depths)


def evidence(a):
    h = hashlib.sha256()
    for key, x in sorted(a.items()):
        h.update(str((key, x.shape, x.dtype.str)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def attach(data, folder, hashes):
    """Join high-rate raw evidence to its own expert run only."""
    from ..current import digest

    n = len(data["state"])
    with np.load(folder / "stack.npz", allow_pickle=False) as z:
        a = dict(z)
    validate(a, n)
    labels = a.pop("labels")
    _, _, blocks = shape_ids(labels)
    with np.load(folder / "contact_stream.npz", allow_pickle=False) as z:
        contact = a["contacts"]
        snapped = contact[(contact[:, 0] % SUB == 7) & (contact[:, 0] < n * SUB)].copy()
        snapped[:, 0] //= SUB
        if not np.array_equal(snapped, z["contacts"]) or not np.array_equal(labels, z["labels"]):
            raise ValueError("D01 contacts differ at camera time")
    poses = np.load(folder / "poses.npy", allow_pickle=False)
    observed = a["pose"][a["decision_ticks"]][:, a["body"][blocks]]
    if not np.array_equal(poses[:, :, :3], observed[:, :, :3]) or not np.allclose(
        abs((poses[:, :, 3:] * observed[:, :, 3:]).sum(-1)), 1, atol=1.0e-6, rtol=0
    ):
        raise ValueError("D01 moved a block relative to its camera recording")
    a["driver"] = acoustic_driver(a, labels)
    a["impacts"] = impact_energy(a["driver"])
    pcm = synthesize(a["driver"])
    rows, window = integrate(*read_surface(a, labels))
    data.update(stack=a, stack_window=window, contacts=rows, hashes=hashes, pcm=pcm, audio_source=AUDIO)
    data["render"].update(
        stack_profile=PROFILE,
        stack_hz=HZ,
        stack_labels=labels.tolist(),
        stack_sha256=evidence(a),
        stack_reader_sha256=digest(Path(__file__)),
        pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
        exposure="Trailing 8 solves per 30 Hz tactile frame. Mean optical RGB with no cross-frame smoothing. Peak deformation is the maximum over the exposure.",
        contact_geometry="40 mm cube with 0.8 mm chamfers, pad coordinates in mm at [0,-6.6,21.5]. Raw solver observations in native/stack.",
        sound="WorldSonus wood_hard_1 approximates the painted beech. Pair onset after eight unloaded ticks. Approach work limited by kinetic energy. No motor or sliding model.",
        audio_origin="Solver tick 7 is decision zero. Driver row 8 closes at sample 200. PCM at the decision belongs to the following interval.",
    )


def verify(ep, meta):
    r = meta["render"]
    src = meta["source"]
    if (
        src["code"] != "D01"
        or r.get("stack_profile") != PROFILE
        or r["stack_hz"] != HZ
        or not {"stack.npz", "poses.npy", "contact_stream.npz", "pilot.npz"}.issubset(src["evidence"])
    ):
        raise ValueError("Unexpected stack sensor evidence")
    a = {k: v[()] for k, v in ep["native/stack"].items()}
    n = len(ep["action"])
    validate(a, n)
    if evidence(a) != r["stack_sha256"]:
        raise ValueError("D01 high-rate evidence changed")
    labels = r["stack_labels"]
    driver = acoustic_driver(a, labels)
    rows, _ = integrate(*read_surface(a, labels))
    s = ep["observation.sensors"]
    mic = s["audio:mic"]
    pcm = mic["waveform"][:]
    if (
        not np.array_equal(a["driver"], driver)
        or not np.array_equal(a["impacts"], impact_energy(driver))
        or not np.array_equal(rows, ep["native/contact_rows"][:])
        or mic.attrs["source"] != AUDIO
        or mic.attrs["driver_hz"] != HZ
        or mic.attrs["driver_delay_samples"] != SAMPLES
        or not np.array_equal(mic["energy_J"][:], a["impacts"].sum(axis=1))
        or hashlib.sha256(pcm.tobytes()).hexdigest() != r["pcm_sha256"]
        or not np.allclose(pre_action_mel(pcm), mic["values"][:], rtol=0, atol=1e-6)
        or any(
            s["tactile_raw:" + side].attrs.get("surface_model") != "D01_chamfered_cube_240Hz"
            for side in SINGLE
        )
    ):
        raise ValueError("D01 changed exposure or microphone")
