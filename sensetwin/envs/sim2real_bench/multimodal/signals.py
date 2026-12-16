"""Contact-driven optical and acoustic *simulation* for isolated pilot recordings.

Normal traction only. No real force calibration or device equivalence is claimed.
The command used by an expert is never an input to either transducer.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from sensetwin.paths import REPO_ROOT
from sensetwin.envs.sim2real_bench.collector_audio_mel import waveform_to_causal_logmel

SINGLE = ("pad_left", "pad_right")
DUAL = ("left_pad_left", "left_pad_right", "right_pad_left", "right_pad_right")
MATERIALS = {
    "O02": "plastic_hard_2",
    "T01": "paper_2",
    "T02": "plastic_hard_2",
    "T03": "plastic_hard_2",
    "T04": "ceramic_2",
    "T08": "plastic_hard_2",
    "T05": "plastic_hard_2",
    "T06": "metal_2",
    "T07": "plastic_hard_2",
    "D01": "wood_hard_1",
    "D02": "metal_2",
    "D03": "paper_2",
    "D04": "wood_medium_2",
    "D05": "ceramic_2",
    "D06": "plastic_hard_2",
    "D07": "plastic_hard_2",
    "D08": "wood_medium_2",
}


def contact_pad(label):
    for side in ("left", "right"):
        if f"/{side}_pad/" in label:
            return "pad_" + side
        for arm in ("left", "right"):
            if f"/Robot{arm.title()}/" in label and label.endswith(f"{side}_finger_grip_pad_col"):
                return f"{arm}_pad_{side}"
    return None


def newton_contacts(stream, n, dual):
    """Project the Newton pad contact points into the local tangent plane in mm."""
    pads = DUAL if dual else SINGLE
    rows, labels = stream["contacts"], stream["labels"]
    if rows.ndim != 2 or rows.shape[1] != 16 or not np.isfinite(rows).all():
        raise ValueError("Invalid contact stream")
    if (
        (rows[:, :3] < 0).any()
        or (rows[:, :3] != np.floor(rows[:, :3])).any()
        or (rows[:, 0] >= n).any()
        or (rows[:, 1:3] >= len(labels)).any()
    ):
        raise ValueError("Unknown shape ID or step")
    parts = []
    for i, label in enumerate(labels):
        pad = contact_pad(str(label))
        if pad not in pads:
            continue
        for k, start in ((1, 3), (2, 6)):
            sel = rows[(rows[:, k] == i) & (rows[:, -1] > 0)]
            if len(sel):
                xy = sel[:, [start, start + 2]].copy() * 1000
                if dual:
                    # PiPER x runs to the tip and z across the pad.
                    xy[:, 1] *= 1 if pad.endswith("left") else -1
                else:
                    xy[:, 1] -= 21.5
                parts.append(np.column_stack((sel[:, 0], np.full(len(sel), pads.index(pad)), xy, sel[:, -1])))
    if not parts:
        raise ValueError("No positive solved pad/object contact")
    return np.concatenate(parts).astype(np.float32)


def organize(rows, n, dual):
    if rows.ndim != 2 or rows.shape[1] != 5 or not np.isfinite(rows).all() or (rows[:, 4] < 0).any():
        raise ValueError("Invalid step/pad/x_mm/y_mm/load_N")
    count = 4 if dual else 2
    if (rows[:, :2] < 0).any() or (rows[:, :2] >= [n, count]).any() or (rows[:, :2] % 1).any():
        raise ValueError("Invalid pad or timing index")
    # Reject stray contacts outside the modeled face; retain the raw rows and excluded counts.
    limits = [12.5, 8.0] if dual else [11.1, 16.2]
    ok = (abs(rows[:, 2:4]) <= np.asarray(limits) + 0.05).all(axis=1)
    loads = np.zeros((n, count), dtype=np.float64)
    selected = rows[ok]
    np.add.at(loads, tuple(selected[:, :2].astype(int).T), selected[:, 4])
    return selected, loads, int((~ok).sum())


def pre_action_mel(wave):
    """The packet ending at t is the last one available to action t."""
    if wave.ndim != 1 or len(wave) % 1600 or not np.isfinite(wave).all():
        raise ValueError("Expected complete 48 kHz packets at 30 Hz")
    preceding = np.concatenate((np.zeros(1600, dtype=np.float32), wave))[: len(wave)]
    return waveform_to_causal_logmel(preceding, len(wave) // 1600, strict_length=True)


def contact_audio(loads, material):
    """WorldSonus modal response to increments in estimated contact elastic energy."""
    if not np.isfinite(loads).all() or (loads < 0).any():
        raise ValueError("Invalid pad loads")
    root = Path(os.environ["WORLDSONUS_ROOT"]).resolve(strict=True)
    sys.path.insert(0, str(root))
    try:
        from worldsonus.physical_synthesis import PhysicalSynthesizer, SynthesisConfig, SR
    finally:
        sys.path.pop(0)
    if SR != 48000:
        raise ValueError("Audio rate must be 48 kHz")
    # Effective compliance is an explicitly provisional contact model, not a microphone measurement.
    stiffness = 25000.0
    energy = np.square(loads.astype(float)) / (2 * stiffness)
    impulses = np.maximum(np.diff(energy, axis=0, prepend=energy[:1]), 0).sum(1)
    synth = PhysicalSynthesizer(
        Path(os.environ["PHYSICAL_MAPPER_ROOT"]), SynthesisConfig(material=material, mechanism="impact")
    )
    try:
        packets = []
        for value in impulses:
            pulse = np.zeros(1600)
            pulse[0] = value
            packets.append(synth.push(pulse, np.zeros((1600, 4))))
        pcm = np.concatenate(packets).astype(np.float32)
    finally:
        synth.close()
    return pcm, pre_action_mel(pcm), impulses, stiffness


@lru_cache
def optics_root():
    root = Path(os.environ["SENSETWIN_OPTICS_ROOT"]).resolve(strict=True)
    lock = json.loads((REPO_ROOT / "configs/twin26/optics.lock.json").read_text(encoding="utf8"))
    for key, digest in lock.items():
        if hashlib.sha256((root / key).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unverified tactile dependency {key}")
    sys.path.insert(0, str(root / "tactile-v2"))
    os.environ["S30_RELEASE"] = str(root / "s30_tacex_sim")
    import paths

    if Path(paths.__file__).resolve() != root / "tactile-v2/paths.py":
        raise RuntimeError("Imported unexpected optics paths")
    paths.CACHE = root / "cache"
    return root


@lru_cache
def g1():
    root = optics_root()
    from elastic import g1_mesh, Solid

    return Solid(g1_mesh(root / "g1-ws.npz"), root / "cache")


def solve_g1_surface(gel, points, surface=None, gap_model=None):
    """Apply the identical pressure model in collection and post-failure analysis."""
    if surface is not None:
        if gap_model is None:
            from .tin_data import tin_gap as gap_model
        gap_mm = gap_model(gel.xy, surface)
    else:
        # A 100 mm shoe approximates contacts for which object geometry is absent.
        dist2 = np.sum((gel.xy[:, None, :] - points[None, :, 2:4]) ** 2, axis=2)
        gap_mm = dist2.min(axis=1) / (2 * 100.0)
    tractions = np.zeros(gel.dof.shape)
    tractions[:, 2] = -gel.normal(gap_mm, load=float(points[:, 4].sum()))[0]
    return gel.solve_surface(tractions)[0]


def xense_frames(rows, n, side, device, *, surfaces=None, gap_model=None):
    from sensetwin.sensors.tactile.taxim_optical import default_xense_calib_dir, get_cached_taxim_model

    gel = g1()
    serial = ("OG000846", "OG001512")[side]
    model = get_cached_taxim_model(calib_dir=str(default_xense_calib_dir(serial)), device=device)
    if model is None:
        raise RuntimeError(f"Missing optical calibration {serial}")
    # Sample the 35x20 FE displacement grid at optical pixel centres.
    grid = np.mgrid[0:34:224j, 0:19:224j]
    if not np.all(np.diff(gel.xy.reshape(35, 20, 2)[0, :, 0]) > 0):
        raise ValueError("Unexpected G1 mesh")
    blank = model.render_batch(np.zeros((1, 224, 224), np.float32))[0][0]
    images = np.broadcast_to(blank, (n, *blank.shape)).copy()
    depth = np.zeros(n, dtype=np.float32)
    loaded = np.unique(rows[:, 0]).astype(int)
    for batch in range(0, len(loaded), 16):
        idx = loaded[batch : batch + 16]
        maps = []
        for step in idx:
            points = rows[rows[:, 0] == step]
            try:
                displacement = solve_g1_surface(
                    gel, points, None if surfaces is None else surfaces[step, side], gap_model
                )
            except ValueError as exc:
                raise ValueError(f"pad {side}, step {step}, load {points[:,4].sum():.3f} N: {exc}") from exc
            mm = np.maximum(0.0, -displacement[gel.top, 2].reshape(35, 20))
            depth[step] = mm.max()
            maps.append(map_coordinates(mm, grid, order=1))
        images[idx] = model.render_batch(np.asarray(maps, np.float32), pre_deformed=True)[0]
    return images, blank, depth


def neote_frames(rows, n, side):
    optics_root()
    from s3_native import S3Pad

    pad = S3Pad(optics="neote_d", seed=42 + side)

    def rgb(im):
        return np.array(Image.fromarray(im).resize((224, 224), Image.Resampling.LANCZOS))

    blank = rgb(pad.blank)
    images = np.broadcast_to(blank, (n, *blank.shape)).copy()
    depth = np.zeros(n, dtype=np.float32)
    for step in np.unique(rows[:, 0]).astype(int):
        points = rows[rows[:, 0] == step]
        force = np.zeros((len(points), 3))
        force[:, 2] = -points[:, 4]
        result = pad.step_forces(points[:, 2:4], force)
        images[step] = rgb(result["rgb"])
        depth[step] = result["peak_mm"]
    return images, blank, depth
