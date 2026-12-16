"""Lossless native sensor archives for incomplete tasks. No robot or camera imputation."""

import json
from pathlib import Path
import tempfile
import wave

import h5py
import numpy as np

from ..current import digest
from .signals import pre_action_mel

NATIVE_ONLY = {"A01", "A02", "A03", "A04", "A05", "O01"}


def pcm16(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 48000, 2):
            raise ValueError("Expected 48 kHz mono PCM16")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        if len(pcm) != wav.getnframes():
            raise ValueError("Truncated waveform")
        return pcm


def decision_windows(code, trial, pcm, arrays):
    """Match exactly what the original audio expert heard to the archived continuous signal."""
    if trial["mode"] != "normal":
        raise ValueError("Only native unmodified listening windows are supported")
    events = trial["clips" if code == "A03" else "events"]
    fed = arrays["trial/fed"]
    if not len(events) or len(fed) != len(events):
        raise ValueError("Incomplete listening history")
    boundaries = []
    for i, event in enumerate(events):
        start = event["shake" if code == "A03" else "frame"] * 1600
        decision = event["decision"] * 1600
        end = event["stop"] * 1600 if code == "A03" else start + 12 * 1600
        if not 0 <= start < end <= decision <= len(pcm):
            raise ValueError("Audio input extends past the decision")
        if not np.array_equal(pcm[start:end], fed[i]) or (
            code == "A03" and not np.array_equal(pcm[start:end], arrays["trial/raw"][i])
        ):
            raise ValueError("Expert audio differs from the native waveform")
        boundaries.append((start, end, decision))
    return np.array(boundaries, dtype=np.int64)


def native_tracks(raw, record):
    code = record["code"]
    if code not in NATIVE_ONLY:
        raise ValueError("Expected native sensor evidence")
    arrays = {}
    for name in record["inventory"]:
        if not name.endswith(".npz") or name == {
            "A01": "jet.npz",
            "A02": "beads.npz",
            "O01": "tool.npz",
            "A03": "fixture.npz",
            "A04": "grinder.npz",
            "A05": "ukulele.npz",
        }.get(code):
            continue
        with np.load(raw / name, allow_pickle=False) as z:
            for key in z.files:
                x = z[key]
                if x.ndim == 0 and x.dtype.kind in "SU":
                    continue  # original metadata remains in the hashed NPZ
                if x.dtype.kind not in "biuf" or not np.isfinite(x).all():
                    raise ValueError(f"Unexpected native array {key}")
                prefix = Path(name).parent.name if code == "O01" else Path(name).stem
                dest = f"{prefix}/{key}"
                if dest in arrays:
                    raise ValueError("Ambiguous source array")
                arrays[dest] = x
    if code == "O01":
        tracks = {"drive": arrays["demos/pcm"]}
        n = len(arrays["demos/controls"])
        if (
            len(tracks["drive"]) != 480 * n
            or arrays["inputs/images"].shape != ((n + 4) // 5, 64, 64, 4)
            or not np.array_equal(arrays["inputs/actions"][:-1], arrays["demos/controls"][1:, :2])
            or any(len(arrays[f"inputs/{key}"]) != n for key in ("state", "force", "mel", "actions"))
        ):
            raise ValueError("O01 causal offset or camera cadence changed")
        # The source has a terminal sentinel. The inspection arrays expose only the n-1 actual commands.
        arrays["inputs/actions"] = arrays["inputs/actions"][:-1]
        arrays["inputs/image_tick"] = np.arange(0, n, 5)
    else:
        folder = raw / code / f"{record['case']:03d}"
        names = {"A04": ["previous-full", "current-full"], "A05": ["trial"]}.get(code, ["mic"])
        tracks = {k: pcm16(folder / (k + ".wav")) for k in names}
        for k, pcm in tracks.items():
            prefix = k.removesuffix("-full") if code == "A04" else "trial"
            if code in ("A02", "A04", "A05") and not np.array_equal(pcm, arrays[prefix + "/pcm"]):
                raise ValueError("Native WAV differs from source PCM")
            if code != "A01":
                name, stride = {
                    "A02": ("frames", 800),
                    "A03": ("path", 1600),
                    "A04": ("button", 1600),
                    "A05": ("track", 1600),
                }[code]
                if len(arrays[prefix + "/" + name]) * stride != len(pcm):
                    raise ValueError("Native clock mismatch")
        if code in ("A03", "A05"):
            path = folder / "trial.json"
            if path.relative_to(raw).as_posix() not in record["inventory"]:
                raise ValueError("Missing decision metadata")
            trial = json.loads(path.read_text(encoding="utf8"))
            arrays["trial/listening_samples"] = decision_windows(
                code, trial, next(iter(tracks.values())), arrays
            )
    for name, pcm in tracks.items():
        if pcm.dtype != np.dtype("<i2") or pcm.ndim != 1 or not np.any(pcm):
            raise ValueError("Missing or empty native waveform")
        key = f"audio/{name}/"
        arrays[key + "pcm"] = pcm
        # A sensor timeline only, relative to this waveform. No inferred action clock.
        frames = len(pcm) // 1600
        if frames < 2:
            raise ValueError("No complete causal windows")
        arrays[key + "end_sample"] = np.arange(1, frames) * 1600
        arrays[key + "mel"] = pre_action_mel(pcm[: frames * 1600].astype("f") / 32768.0)[1:]
    return arrays, tracks


def export_native(raw, record, output):
    """Keep the original expert verdict, including failed attempts, outside the trajectory loader."""
    from sensetwin.learning.twin26.data_manifest import DatasetContractError, require_current_dataset

    key = raw.name
    arrays, tracks = native_tracks(raw, record)
    meta = dict(
        source=dict(
            task_id=record["task_id"],
            task_version=record["version"],
            case=record["case"],
            code=record["code"],
            expert=record["expert"],
            evidence={k: v["sha256"] for k, v in record["inventory"].items()},
        ),
        space="native_partial",
        sim2real_contract=dict(collection_split="pilot"),
        sample_rate_hz=48000,
        mel_clock="30 Hz relative to each PCM origin. Exclusive end_sample, no inferred action alignment.",
        listening_columns=["start", "end_exclusive", "decision"],
        gap=record["gap"],
    )
    folder = output / "native"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (key + ".h5")
    media = output / "diagnostics"
    media.mkdir(exist_ok=True, parents=True)
    clips = []
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp) / path.name
        with h5py.File(stage, "w") as h:
            h.attrs["manifest"] = json.dumps(meta, allow_nan=False)
            for name, x in arrays.items():
                h.create_dataset(name, data=x, compression="lzf" if x.ndim else None)
        with h5py.File(stage, "r") as h:
            if json.loads(h.attrs["manifest"]) != meta:
                raise ValueError("Native receipt mismatch")
            for name, x in arrays.items():
                if h[name].dtype != x.dtype or not np.array_equal(h[name][()], x):
                    raise ValueError(f"Native readback failed for {name}")
            for track in tracks:
                dest = media / (key + "-" + track + ".wav")
                pcm = h[f"audio/{track}/pcm"][:]
                with wave.open(str(dest), "wb") as w:
                    w.setparams((1, 2, 48000, len(pcm), "NONE", "not compressed"))
                    w.writeframes(pcm.tobytes())
                if not np.array_equal(pcm16(dest), pcm):
                    raise ValueError("WAV readback failed")
                clips.append(dict(file=dest.name, track=track, sha256=digest(dest), samples=len(pcm)))
        try:
            require_current_dataset(stage)
        except DatasetContractError:
            pass
        else:
            raise ValueError("Training admitted a partial record")
        for clip in clips:
            ds = NativeAudioDataset(stage, clip["track"])
            for i in (0, len(ds) - 1):
                sample = ds[i]
                if not np.array_equal(sample["preceding_pcm16"], tracks[ds.track][i * 1600 : (i + 1) * 1600]):
                    raise ValueError("Native diagnostic audio loader offset")
        stage.replace(path)
    return dict(
        listening_samples=(
            arrays["trial/listening_samples"].tolist() if "trial/listening_samples" in arrays else []
        ),
        file=str(path.relative_to(output)),
        sha256=digest(path),
        clips=clips,
        arrays={k: list(x.shape) for k, x in arrays.items()},
        training_admitted=False,
    )


class NativeAudioDataset:
    """Read one diagnostic audio stream at its own clock. No fabricated action or image keys."""

    def __init__(self, path, track=None):
        self.path = Path(path)
        with h5py.File(self.path, "r") as h:
            meta = json.loads(h.attrs["manifest"])
            if (
                meta.get("space") != "native_partial"
                or meta["source"]["code"] not in NATIVE_ONLY
                or meta["sim2real_contract"]["collection_split"] != "pilot"
                or meta["sample_rate_hz"] != 48000
            ):
                raise ValueError("Expected native sensor evidence")
            tracks = list(h["audio"])
            if track is None and len(tracks) != 1:
                raise ValueError("Select one independent audio track by name")
            self.track = tracks[0] if track is None else track
            if self.track not in tracks:
                raise KeyError(self.track)
            g = h["audio"][self.track]
            pcm = g["pcm"]
            self.n = len(pcm) // 1600 - 1
            if (
                pcm.ndim != 1
                or pcm.dtype != np.dtype("<i2")
                or self.n < 1
                or g["mel"].shape != (self.n, 64, 16, 1)
                or not np.array_equal(g["end_sample"][:], np.arange(1, self.n + 1) * 1600)
            ):
                raise ValueError("Invalid diagnostic audio timeline")
            self.source = meta["source"]

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        if not 0 <= index < self.n:
            raise IndexError(index)
        with h5py.File(self.path, "r") as h:
            g = h["audio"][self.track]
            end = int(g["end_sample"][index])
            return dict(
                audio_mel=g["mel"][index].transpose(2, 0, 1).copy(),
                preceding_pcm16=g["pcm"][end - 1600 : end],
                end_sample=end,
                seconds=end / 48000.0,
            )
