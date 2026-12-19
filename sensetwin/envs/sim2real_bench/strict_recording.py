"""Lossless Bench microphone evidence with independent model replay."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np

from sensetwin.sensors.audio.online_pbr import CausalMel, SR
from sensetwin.sensors.audio.pbr_engine.render.string_archive import restore

from .collector_audio_scene import MIC

WIDTH = SR // 30


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Recording:
    payload: bytes
    digest: str
    reference: str
    tension_n_rad: float | None
    pressure: np.ndarray
    patches: np.ndarray
    kind: str = "strings"

    def blocks(self, samples):
        if self.kind == "fill":
            from .aud03_adapter import replay_fill
            return replay_fill(self.payload, self.digest, samples,
                               self.reference)
        if self.kind == "liquid":
            from .aud01_adapter import replay_liquid
            raw = replay_liquid(self.payload, self.digest, samples,
                                self.reference)
            return raw.reshape(-1, WIDTH, 1)
        require(self.kind == "strings", "unknown receiver model")
        return self.strings(samples)

    def strings(self, samples):
        gain = self.tension_n_rad
        require(np.asarray(gain).dtype.kind in "iuf", "invalid shaft gain")
        require(np.ndim(gain) == 0, "invalid shaft gain")
        session, nuts, tips = restore(
            self.payload, self.digest, samples,
            calibration=(self.reference, gain),
        )
        for start in range(0, samples, WIDTH):
            segment = slice(start, start + WIDTH)
            trial = session.render(start, nuts[segment], tips[segment])
            yield trial.pressure_pa

    def verify(self):
        require(self.reference.strip(), "missing calibration reference")
        frames, bins, history = self.patches.shape
        require(self.pressure.shape[:2] == (frames, WIDTH),
                "incomplete pressure")
        blocks = self.blocks(frames * WIDTH)
        mel = CausalMel(bins, history)
        for i, pressure in zip(range(frames), blocks, strict=True):
            require(np.array_equal(pressure, self.pressure[i]),
                    "pressure replay mismatch")
            patch = mel.push(pressure[:, 0])
            require(np.array_equal(patch, self.patches[i]),
                    "feature replay mismatch")
        return self

    def save(self, path):
        stream = BytesIO()
        np.savez(
            stream, model=np.frombuffer(self.payload, dtype=np.uint8),
            digest=self.digest, reference=self.reference,
            kind=self.kind, pressure_pa=self.pressure,
            **self.shaft(),
            observed=self.patches, receiver_m=MIC, sample_rate=SR,
        )
        stream.seek(0)
        replay(stream)
        with path.open("xb") as output:
            output.write(stream.getbuffer())

    def shaft(self):
        if self.kind == "strings":
            return dict(tension_n_rad=self.tension_n_rad)
        return {}


def replay(path):
    """Restore the original drive and compare every raw receiver sample."""
    with np.load(path, allow_pickle=False) as data:
        require(np.array_equal(data["receiver_m"], MIC), "receiver moved")
        require(data["sample_rate"].item() == SR, "wrong sample rate")
        recording = Recording(
            data["model"].tobytes(), data["digest"].item(),
            data["reference"].item(), _shaft(data),
            data["pressure_pa"], data["observed"],
            str(data.get("kind", "strings")),
        )
    return recording.verify()


def _shaft(data):
    if "tension_n_rad" in data:
        return data["tension_n_rad"].item()
