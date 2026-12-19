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
    tension_n_rad: float
    pressure: np.ndarray
    patches: np.ndarray

    def verify(self):
        require(self.reference.strip(), "missing calibration reference")
        require(0 < self.tension_n_rad < np.inf, "invalid shaft gain")
        frames, bins, history = self.patches.shape
        require(self.pressure.shape[:2] == (frames, WIDTH),
                "incomplete pressure")
        session, nuts, tips = restore(
            self.payload, self.digest, frames * WIDTH,
        )
        mel = CausalMel(bins, history)
        for i in range(frames):
            start = i * WIDTH
            segment = slice(start, start + WIDTH)
            trial = session.render(start, nuts[segment], tips[segment])
            pressure = trial.pressure_pa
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
            tension_n_rad=self.tension_n_rad, pressure_pa=self.pressure,
            observed=self.patches, receiver_m=MIC, sample_rate=SR,
        )
        stream.seek(0)
        replay(stream)
        with path.open("xb") as output:
            output.write(stream.getbuffer())


def replay(path):
    """Restore the original drive and compare every raw receiver sample."""
    with np.load(path, allow_pickle=False) as data:
        require(np.array_equal(data["receiver_m"], MIC), "receiver moved")
        require(data["sample_rate"].item() == SR, "wrong sample rate")
        recording = Recording(
            data["model"].tobytes(), data["digest"].item(),
            data["reference"].item(), data["tension_n_rad"].item(),
            data["pressure_pa"], data["observed"],
        )
    return recording.verify()
