"""Portable liquid calibration and matched sparse solver evidence."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256

from sensetwin.sensors.audio.pbr_engine.render.particle_calibration import (
    Mark, Reference,
)
from sensetwin.sensors.audio.pbr_engine.render.particle_sources import (
    Drive, require,
)


@dataclass(frozen=True)
class Model:
    target: str
    validation: str
    response_recording: str
    receiver_m: tuple
    center_m: tuple
    radius_m: float
    response: tuple
    references: tuple[Reference, ...]
    seed: int


def pack(model, windows):
    data = dict(version=1, model=asdict(model), windows=windows)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    payload = payload.encode()
    return payload, sha256(payload).hexdigest()


def _reference(data):
    return Reference(
        data["recording"], Drive(**data["drive"]), data["radiated_j"],
        tuple(Mark(**m) for m in data["marks"]),
    )


def unpack(payload, digest):
    require(sha256(payload).hexdigest() == digest, "liquid digest")
    data = json.loads(payload)
    require(data["version"] == 1, "unsupported liquid evidence")
    model = data["model"]
    model["references"] = tuple(map(_reference, model["references"]))
    return Model(**model), data["windows"]
