"""Lossless Bench microphone evidence with independent model replay."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np

from sensetwin.sensors.audio.online_pbr import SR

from .audio_publication import (
    checked, checksum, exact, require, stage, verify_fields,
)
from .aud05_capture import TASK, scene_digest
from .collector_audio_scene import MIC
from .strict_microphone import Microphone, Stream, decode

WIDTH = SR // 30
OUTPUTS = frozenset(("pa", "adc", "features", "config"))


def selection(outputs):
    selected = frozenset(outputs)
    require(selected <= OUTPUTS, "unknown strict audio output")
    return selected


def close(actual, expected):
    require(actual.shape == expected.shape, "replay shape mismatch")
    require(np.isfinite(actual).all(), "nonfinite replay")
    return np.allclose(actual, expected, rtol=1e-6, atol=1e-10)


def _stack(blocks):
    return np.stack(blocks) if blocks else None


def trace(block):
    """Ordered contact forces, signed work and losses at each sample."""
    rows = block.intervals.rows
    return np.column_stack((rows[:, :3], rows[:, -7:-1]))


@dataclass(frozen=True)
class Recording:
    payload: bytes
    digest: str
    reference: str
    tension_n_rad: float | None
    pressure: np.ndarray | None
    patches: np.ndarray | None
    adc: np.ndarray | None
    microphone: Microphone
    fingerprint: str
    kind: str = "strings"
    layout: tuple[int, int, int] | None = None
    raw: object | None = None
    evidence: np.ndarray | None = None
    opening: dict | None = None

    @property
    def frames(self):
        return self.shape[0]

    @property
    def shape(self):
        return self.layout or self.patches.shape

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
        from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
            restore,
        )

        gain = self.tension_n_rad
        require(np.asarray(gain).dtype.kind in "iuf", "invalid shaft gain")
        require(np.ndim(gain) == 0, "invalid shaft gain")
        session, nuts, tips = restore(
            self.payload, self.digest, samples,
            calibration=(self.reference, gain),
        )
        self._validate_evidence()
        for start in range(0, samples, WIDTH):
            segment = slice(start, start + WIDTH)
            trial = session.render(start, nuts[segment], tips[segment])
            i = start // WIDTH
            exact("contact and work", trace(trial), self.evidence[i], i)
            yield trial.pressure_pa

    def verify(self):
        require(self.reference.strip(), "missing calibration reference")
        require(all(x is not None for x in (
            self.patches, self.pressure, self.adc,
        )), "incomplete strict ADC archive")
        frames, bins, history = self.patches.shape
        require(min(frames, bins, history) > 0, "empty recording")
        identity = self.microphone.fingerprint((bins, history))
        require(identity == self.fingerprint,
                "microphone identity mismatch")
        require(self.adc.shape == (frames, WIDTH), "incomplete ADC")
        require(self.adc.dtype == np.int32, "invalid ADC codes")
        require(self.pressure.shape[:2] == (frames, WIDTH),
                "incomplete pressure")
        self._check_path()
        blocks = self.blocks(frames * WIDTH)
        stream = Stream(self.microphone, bins, history)
        for i, pressure in zip(range(frames), blocks, strict=True):
            if self.kind == "strings":
                exact("pressure", pressure, self.pressure[i], i)
                codes, patch = stream.push(pressure)
                exact("ADC", codes, self.adc[i], i)
                exact("feature", patch, self.patches[i], i)
                continue
            require(close(pressure, self.pressure[i]),
                    "pressure replay mismatch")
            codes, patch = stream.push(self.pressure[i])
            require(np.array_equal(codes, self.adc[i]),
                    "ADC replay mismatch")
            require(close(patch, self.patches[i]),
                    "feature replay mismatch")
        return self

    def _check_path(self):
        arrival = self.microphone.arrival
        if arrival is None:
            return
        require(self.kind == "strings", "missing A05 arrival evidence")
        with np.load(BytesIO(self.payload), allow_pickle=False) as data:
            arrival.check(data["distances_m"])

    def save(self, path, outputs=OUTPUTS):
        selected = selection(outputs)
        if not selected:
            return
        data = dict(
            model=np.frombuffer(self.payload, dtype=np.uint8),
            digest=self.digest, reference=self.reference,
            kind=self.kind, strict_version=2, frames=self.frames,
            receiver_m=MIC, sample_rate=SR,
            **self.shaft(), **self.signals(selected),
            **self.drive_identity(),
        )
        if self.kind == "strings":
            self._validate_evidence()
            data.update(strict_version=3, task=TASK, world=0,
                        scene_digest=scene_digest(), evidence=self.evidence)
            data.update(self.opening or {})
            data["has_equilibrium"] = bool(self.opening)
            with stage(path) as output:
                np.savez(output, **data, archive_digest=checksum(data))
            return
        stream = BytesIO()
        np.savez(stream, **data)
        with path.open("xb") as output:
            output.write(stream.getbuffer())

    def _validate_evidence(self):
        require(np.shape(self.evidence) == (self.frames, WIDTH, 9),
                "missing A05 contact and work evidence")
        require(np.isfinite(self.evidence).all(), "nonfinite A05 evidence")

    def drive_identity(self):
        if self.raw is None:
            return {}
        return dict(drive_sha256=self.raw.digest)

    def signals(self, selected):
        fields = {}
        if "pa" in selected:
            fields["pressure_pa"] = self.pressure
        if "adc" in selected:
            fields["adc_codes"] = self.adc
        return fields | self.observations(selected)

    def observations(self, selected):
        fields = {}
        if "features" in selected:
            fields["observed"] = self.patches
        if "config" in selected:
            shape = self.shape[1:]
            fields["microphone_json"] = self.microphone.encode(shape)
            fields["microphone_digest"] = self.fingerprint
        return fields

    def shaft(self):
        if self.kind == "strings":
            return dict(tension_n_rad=self.tension_n_rad)
        return {}


def _version(data):
    version = data.get("strict_version", np.array(0)).item()
    kind = data.get("kind", np.array("")).item()
    if kind == "strings":
        require(version == 3, "expected A05 strict version 3")
        require(data["task"].item() == TASK, "invalid A05 task")
        require(data["world"].item() == 0, "invalid A05 world")
        require(data["scene_digest"].item() == scene_digest(),
                "A05 graph or geometry changed")
        return True
    require(version == 2, "expected version 2 strict ADC archive")
    return False


@checked
def replay(path):
    """Restore the original drive and compare every raw receiver sample."""
    with np.load(path, allow_pickle=False) as data:
        strings = _version(data)
        _complete(data)
        require(np.array_equal(data["receiver_m"], MIC), "receiver moved")
        require(data["sample_rate"].item() == SR, "wrong sample rate")
        evidence = opening = None
        if strings:
            required = {"evidence", "tension_n_rad", "archive_digest"}
            missing = sorted(required.difference(data.files))
            require(not missing, f"missing A05 evidence {missing}")
            data = verify_fields(data)
            evidence = data["evidence"]
            opening = _opening(data)
        patches = data["observed"]
        config = data["microphone_json"].item()
        recording = Recording(
            data["model"].tobytes(), data["digest"].item(),
            data["reference"].item(), _shaft(data),
            data["pressure_pa"], patches,
            data["adc_codes"], decode(config, patches.shape[1:]),
            data["microphone_digest"].item(), data["kind"].item(),
            evidence=evidence, opening=opening,
        )
        require(len(recording.patches) == data["frames"].item(),
                "frame count mismatch")
    return recording.verify()


def _opening(data):
    if not data["has_equilibrium"].item():
        return {}
    keys = ("opening.displacement", "opening.saddle_m", "opening.take_up_m")
    for key in keys:
        value = data[key]
        require(value.ndim == 1, f"invalid {key}")
        require(value.size > 0, f"empty {key}")
        require(np.isfinite(value).all(), f"nonfinite {key}")
    require(data["opening.saddle_m"].shape == (3,), "invalid saddle")
    return {key: data[key] for key in keys}


def _complete(data):
    needed = {
        "model", "digest", "reference", "kind", "frames", "sample_rate",
        "receiver_m", "pressure_pa", "observed", "adc_codes",
        "microphone_json", "microphone_digest",
    }
    missing = sorted(needed.difference(data.files))
    require(not missing, f"incomplete strict ADC archive, missing {missing}")


def _shaft(data):
    if "tension_n_rad" in data:
        return data["tension_n_rad"].item()
