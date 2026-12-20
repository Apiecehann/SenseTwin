"""Bind the fixed Bench microphone and its repeatable noise sequence."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256

from sensetwin.sensors.audio.acquisition import Acquisition
from sensetwin.sensors.audio.online_pbr import CausalMel
from sensetwin.sensors.audio.microphone_models import (
    MicrophoneModel, resolve_microphone,
)


@dataclass(frozen=True)
class Microphone:
    device: MicrophoneModel
    seed: int

    def __post_init__(self):
        if self.device.polar_pressure != 1:
            raise ValueError("directional microphone needs arrival evidence")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("invalid microphone seed")

    def encode(self, shape):
        config = dict(asdict(self), feature_shape=shape)
        return json.dumps(config, sort_keys=True, default=float)

    def fingerprint(self, shape):
        return sha256(self.encode(shape).encode()).hexdigest()


class Stream:
    """Project the first receiver into signed codes and policy features."""

    def __init__(self, mic, bins, history):
        self.acquisition = Acquisition([mic.device], seed=mic.seed)
        self.mel = CausalMel(bins, history)

    def push(self, pressure):
        digital = self.acquisition.process(pressure[:, 0][None, :])
        return digital.codes[0], self.mel.push(digital.samples[0])


def microphone(model="empirical_reference", overrides=None, seed=0):
    return Microphone(resolve_microphone(model, overrides), seed)


def decode(text, shape):
    config = json.loads(text)
    settings = config["device"]
    mic = microphone(settings.pop("model"), settings, config["seed"])
    if mic.encode(shape) != text:
        raise ValueError("invalid microphone configuration")
    return mic
