"""Bind the fixed Bench microphone and its repeatable noise sequence."""

import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256

import numpy as np
from scipy.spatial.transform import Rotation

from sensetwin.sensors.audio.pbr_engine.core.microphone import MicrophonePose
from sensetwin.sensors.audio.pbr_engine.core.polar import FirstOrder, Measured
from sensetwin.sensors.audio.acquisition import Acquisition
from sensetwin.sensors.audio.online_pbr import CausalMel
from sensetwin.sensors.audio.microphone_models import (
    MicrophoneModel, resolve_microphone,
)

from .collector_audio_scene import MIC


@dataclass(frozen=True)
class Arrival:
    source: tuple
    rotation: tuple
    measured: dict | None

    def vector(self):
        MicrophonePose(MIC, self.rotation)
        source = np.asarray(self.source)
        if source.shape != (3,) or source.dtype.kind not in "iuf":
            raise ValueError("invalid source position")
        delta = source - MIC
        if not 0 < np.linalg.norm(delta) < np.inf:
            raise ValueError("invalid source distance")
        return delta

    def check(self, paths):
        distances = np.asarray(paths)
        if distances.shape != (distances.size, 1) or not distances.size:
            raise ValueError("expected a single exterior port")
        distance = np.linalg.norm(self.vector())
        if not np.isclose(distance, distances[0, 0], rtol=1e-9, atol=0):
            raise ValueError("source distance mismatch")

    def taps(self, fraction):
        delta = self.vector()
        local = Rotation.from_quat(self.rotation).inv().apply(delta)
        pattern = FirstOrder(fraction)
        if self.measured is not None:
            if fraction != 1:
                raise ValueError("choose one directional response")
            pattern = Measured(**self.measured)
        return pattern.taps(local[None, :] / np.linalg.norm(delta))[0]


def _measurement(pattern):
    if pattern is None:
        return None
    if not isinstance(pattern, Measured):
        raise ValueError("expected a measured polar response")
    return dict(directions=pattern.directions.tolist(),
                responses=pattern.responses.tolist())


@dataclass(frozen=True)
class Microphone:
    device: MicrophoneModel
    seed: int
    arrival: Arrival | None = None

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("invalid microphone seed")

    def bind(self, model, cfg, pattern):
        if self.device.polar_pressure == 1 and pattern is None:
            return self
        return self._directional(model, cfg, pattern)

    def _directional(self, model, cfg, pattern):
        from .aud05_strings import Instrument

        source = getattr(model, "direct_source_m", None)
        if not isinstance(model, Instrument) or source is None:
            raise ValueError("directional microphone needs arrival evidence")
        arrival = Arrival(tuple(source), tuple(cfg.rot),
                          _measurement(pattern))
        arrival.check(model.distances_m)
        return replace(self, arrival=arrival)

    def taps(self):
        if self.arrival is not None:
            return self.arrival.taps(self.device.polar_pressure)
        if self.device.polar_pressure != 1:
            raise ValueError("missing arrival evidence")
        return np.ones(1)

    def encode(self, shape):
        config = dict(asdict(self), feature_shape=shape)
        if self.arrival is None:
            config.pop("arrival")
        return json.dumps(config, sort_keys=True, default=float)

    def fingerprint(self, shape):
        return sha256(self.encode(shape).encode()).hexdigest()


class Stream:
    """Project the first receiver into signed codes and policy features."""

    def __init__(self, mic, bins, history):
        self.taps = mic.taps()
        self.tail = np.zeros(len(self.taps) - 1)
        self.acquisition = Acquisition([mic.device], seed=mic.seed)
        self.mel = CausalMel(bins, history)

    def push(self, pressure):
        raw = np.concatenate((self.tail, pressure[:, 0]))
        signal = np.convolve(raw, self.taps, mode="valid")
        digital = self.acquisition.process(signal[None, :])
        self.tail = raw[len(signal):].copy()
        return digital.codes[0], self.mel.push(digital.samples[0])


def microphone(model="empirical_reference", overrides=None, seed=0):
    return Microphone(resolve_microphone(model, overrides), seed)


def decode(text, shape):
    config = json.loads(text)
    settings = config["device"]
    mic = microphone(settings.pop("model"), settings, config["seed"])
    if "arrival" in config:
        mic = replace(mic, arrival=Arrival(**config["arrival"]))
    if mic.encode(shape) != text:
        raise ValueError("invalid microphone configuration")
    return mic
