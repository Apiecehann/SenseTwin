"""Lossless, sample-zero evidence for a complete string episode."""

from dataclasses import dataclass, fields
from hashlib import sha256
from io import BytesIO
from zipfile import BadZipFile

import numpy as np

from ..core.constants import SR
from ..physics.cavity_modes import CavityModes, CavityState, Port
from ..physics.exterior import Exterior
from ..physics.exterior_fit import LossSource
from ..physics.string_bridge import Load
from ..physics.string_mesh import Body, String, array, require
from ..physics.string_pick import Pick
from .string_session import StringSession


def _put(data, prefix, record):
    for field in fields(record):
        data[prefix + field.name] = getattr(record, field.name)


def _group(data, prefix, records):
    data[prefix + "count"] = len(records)
    for i, record in enumerate(records):
        _put(data, f"{prefix}{i}.", record)


def _cavity(data, prefix, load):
    bank = load.state.modes
    data[prefix + "trace"] = load.trace
    data[prefix + "omega"] = bank.omega
    data[prefix + "coordinates"] = load.state._x
    rows = zip(bank.kinds, bank.area_m2, bank.mean, strict=True)
    _group(data, prefix + "port.", [Port(*row) for row in rows])


def _snapshot(body, strings, pick, tip, exterior, sources, trace, paths,
              cavities):
    data = dict(version=2, sample_rate=SR, tip_m=tip, outward_trace=trace,
                distances_m=paths, cavity_count=len(cavities))
    _put(data, "body.", body)
    _put(data, "pick.", pick)
    _put(data, "exterior.", exterior)
    _group(data, "string.", strings)
    _group(data, "loss.", sources)
    for index, load in enumerate(cavities):
        _cavity(data, f"cavity.{index}.", load)
    return {k: np.array(v, copy=True) for k, v in data.items()}


def _scalar(data, key):
    value = data.pop(key)
    require(value.ndim == 0, f"expected scalar {key}")
    return value.item()


def _integer(data, key):
    value = _scalar(data, key)
    require(type(value) is int, f"expected integer {key}")
    return value


def _indices(data, key):
    n = _integer(data, key)
    require(0 <= n <= len(data), f"invalid count {key}")
    return range(n)


def _field(data, prefix, field):
    key = prefix + field.name
    if field.type is np.ndarray:
        return data.pop(key)
    if field.type is int:
        return _integer(data, key)
    return _scalar(data, key)


def _record(data, prefix, cls):
    if cls is String:
        data.setdefault(prefix + "relaxation_s", np.array(0.0))
    return cls(**{f.name: _field(data, prefix, f) for f in fields(cls)})


def _records(data, prefix, cls):
    rows = _indices(data, prefix + "count")
    return [_record(data, f"{prefix}{i}.", cls) for i in rows]


def _load(data, prefix, modes):
    ports = _records(data, prefix + "port.", Port)
    omega = data.pop(prefix + "omega")
    require(omega.ndim == 1 and omega.size, "missing cavity modes")
    state = CavityState(CavityModes(omega, ports))
    x = data.pop(prefix + "coordinates")
    require(x.shape == omega.shape and x.dtype == complex,
            "invalid initial cavity state")
    state._x[:] = x
    trace = array(data.pop(prefix + "trace"), (len(ports), modes))
    return Load(state, trace)


def _session(data):
    version = _integer(data, "version")
    require(version in (1, 2), "unsupported string evidence")
    require(_integer(data, "sample_rate") == SR, "wrong string clock")
    body = _record(data, "body.", Body)
    strings = _records(data, "string.", String)
    data.setdefault("pick.progressive_m", np.array(0.0))
    data.setdefault("pick.damping_s_m", np.array(0.0))
    pick = _record(data, "pick.", Pick)
    exterior = _record(data, "exterior.", Exterior)
    sources = _records(data, "loss.", LossSource)
    indices = _indices(data, "cavity_count")
    loads = [_load(data, f"cavity.{i}.", body.omega.size) for i in indices]
    session = StringSession(
        body, strings, pick, data.pop("tip_m"), exterior=exterior,
        sources=sources, outward_trace=data.pop("outward_trace"),
        distances_m=data.pop("distances_m"), cavities=loads,
    )
    session._state.legacy_factor = version == 1
    require(not data, "unexpected string evidence")
    return session, strings, pick


def _numeric(key, value):
    complex_ok = key.endswith((".coordinates", ".pressure_transfer",
                               ".force_impedance"))
    kinds = "iufc" if complex_ok else "iuf"
    require(value.dtype.kind in kinds, f"invalid type for {key}")
    require(np.isfinite(value).all(), f"nonfinite {key}")


def _validate(data):
    for key, value in data.items():
        if key.endswith((".kind", ".reference", ".includes_exterior")):
            require(value.dtype.kind in "Ub", f"invalid provenance {key}")
            continue
        _numeric(key, value)


def _coverage(count, expected):
    require(type(expected) is int and expected > 0, "invalid episode size")
    require(count == expected, "incomplete string episode")


def shaft_rate(strings, pick, gain):
    wire = strings[pick.string]
    rate = np.zeros(len(strings))
    rate[pick.string] = wire.length_m / wire.axial_rigidity_n * gain
    return rate


@dataclass(frozen=True)
class Shaft:
    reference: str
    tension_n_rad: float
    angles_rad: np.ndarray
    stride: int

    def check(self, strings, pick, nuts):
        require(isinstance(self.reference, str), "invalid shaft reference")
        require(self.reference.strip(), "missing shaft reference")
        gain = self.tension_n_rad
        require(0 < gain < np.inf, "invalid shaft gain")
        angles = self.angles_rad
        require(angles.ndim == 1 and angles.dtype == float,
                "invalid shaft readings")
        require(type(self.stride) is int and self.stride > 0,
                "invalid shaft cadence")
        _coverage((angles.size - 1) * self.stride, len(nuts))
        rate = shaft_rate(strings, pick, gain)
        positions = (angles - angles[0])[:, None] * rate
        for i, start in enumerate(positions[:-1]):
            end = positions[i + 1]
            expected = np.linspace(start, end, self.stride + 1)[1:]
            block = nuts[i * self.stride:(i + 1) * self.stride]
            require(np.array_equal(expected, block), "shaft drive mismatch")


def _shaft(data, calibration):
    if calibration is None and "shaft.reference" not in data:
        return None
    drive = _record(data, "shaft.", Shaft)
    if calibration is not None:
        require(calibration == (drive.reference, drive.tension_n_rad),
                "shaft calibration mismatch")
    return drive


class StringRecorder:
    """Retain detached inputs only after each block succeeds."""

    def __init__(self, body, strings, pick, tip_m, *, exterior, sources,
                 outward_trace, distances_m, cavities=()):
        loads = tuple(cavities)
        unique = {id(load.state) for load in loads}
        require(len(unique) == len(loads), "duplicate acoustic state")
        self._initial = _snapshot(
            body, tuple(strings), pick, tip_m, exterior, tuple(sources),
            outward_trace, distances_m, loads,
        )
        _validate(self._initial)
        self._live, wires, _ = _session(self._initial.copy())
        self._width = len(wires)
        self._blocks = []

    @property
    def position(self):
        return self._live.position

    def render(self, start_sample, takeup_m, tips_m):
        count = len(tips_m)
        _numeric("takeup_m", np.asarray(takeup_m))
        _numeric("tips_m", np.asarray(tips_m))
        nuts = array(takeup_m, (count, self._width))
        tips = array(tips_m, (count, 3))
        block = self._live.render(start_sample, nuts, tips)
        self._blocks.append((nuts, tips))
        return block

    def finish(self, expected_samples, *, shaft=None):
        """Return NPZ bytes and their detached SHA-256 hex digest."""
        _coverage(self.position, expected_samples)
        nuts, tips = zip(*self._blocks)
        stream = BytesIO()
        data = self._initial.copy()
        if shaft is not None:
            _put(data, "shaft.", shaft)
        np.savez(stream, **data, sample=np.arange(self.position),
                 takeup_m=np.vstack(nuts), tips_m=np.vstack(tips))
        payload = stream.getvalue()
        return payload, sha256(payload).hexdigest()


def _read(payload):
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        names = archive.files
        require(len(names) == len(set(names)), "duplicate evidence")
        data = dict(archive)
    _validate(data)
    return data


def _restore(data, expected, calibration):
    clock = data.pop("sample")
    _coverage(clock.size, expected)
    require(clock.dtype.kind in "iu", "invalid clock type")
    require(np.array_equal(clock, np.arange(expected)), "unordered samples")
    tips = data.pop("tips_m")
    nuts = data.pop("takeup_m")
    require(tips.dtype == nuts.dtype == float, "invalid trajectory precision")
    shaft = _shaft(data, calibration)
    session, strings, pick = _session(data)
    nuts = array(nuts, (expected, len(strings)))
    if shaft is not None:
        shaft.check(strings, pick, nuts)
    return session, nuts, array(tips, (expected, 3))


def restore(payload, sha256_hex, expected_samples, *, calibration=None):
    """Return a fresh session, take-up and pick endpoints in sample order."""
    require(sha256(payload).hexdigest() == sha256_hex, "checksum mismatch")
    try:
        return _restore(_read(payload), expected_samples, calibration)
    except (BadZipFile, KeyError, TypeError, IndexError, EOFError,
            AttributeError, OverflowError) as exc:
        raise ValueError("invalid string evidence") from exc
