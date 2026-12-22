"""Lossless, sample-zero evidence for a complete string episode."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from zipfile import BadZipFile

import numpy as np

from ..core.constants import SR
from ..core.numeric import numeric
from ..physics.cavity_modes import CavityModes, CavityState, Port
from ..physics.exterior import Exterior
from ..physics.exterior_fit import LossSource
from ..physics.string_bridge import Load
from ..physics.string_mesh import Body, array, require
from .response_records import (
    _scalar, _group, _indices, _integer, _put, _record, _records,
    check_wires, put_wires, wires,
)
from .string_session import StringSession


def _cavity(data, prefix, load):
    bank = load.state.modes
    data[prefix + "trace"] = load.trace
    data[prefix + "omega"] = bank.omega
    data[prefix + "coordinates"] = load.state._x
    rows = zip(bank.kinds, bank.area_m2, bank.mean, strict=True)
    _group(data, prefix + "port.", [Port(*row) for row in rows])


def _snapshot(body, strings, pick, tip, exterior, sources, trace, paths,
              cavities, graph):
    data = dict(version=4, sample_rate=SR, tip_m=tip, outward_trace=trace,
                distances_m=paths, cavity_count=len(cavities))
    _put(data, "body.", body)
    put_wires(data, strings, pick, graph)
    _put(data, "exterior.", exterior)
    _group(data, "loss.", sources)
    for index, load in enumerate(cavities):
        _cavity(data, f"cavity.{index}.", load)
    return {k: np.array(v, copy=True) for k, v in data.items()}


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
    data.pop("version")
    policy = _scalar(data, "first_contact")
    require(policy in ("A", "B"), "unknown first contact policy")
    require(_integer(data, "sample_rate") == SR, "wrong string clock")
    body = _record(data, "body.", Body)
    exterior = _record(data, "exterior.", Exterior)
    sources = _records(data, "loss.", LossSource)
    indices = _indices(data, "cavity_count")
    loads = [_load(data, f"cavity.{i}.", body.omega.size) for i in indices]
    strings, pick, graph = wires(data, body, loads)
    session = StringSession(
        body, strings, pick, data.pop("tip_m"), exterior=exterior,
        sources=sources, outward_trace=data.pop("outward_trace"),
        distances_m=data.pop("distances_m"), cavities=loads,
    )
    session.graph = graph
    require(not data, "unexpected string evidence")
    return session, strings, pick, policy


def _numeric(key, value):
    complex_ok = key.endswith((".coordinates", ".pressure_transfer",
                               ".force_impedance"))
    kinds = "iufc" if complex_ok else "iuf"
    require(value.dtype.kind in kinds, f"invalid type for {key}")
    require(np.isfinite(value).all(), f"nonfinite {key}")


def _validate_field(key, value, graph):
    text = key.endswith((".kind", ".reference", ".name", ".port"))
    named = graph and key.endswith(".string")
    metadata = ("algorithm", "precision", "backend", "first_contact",
                "declaration")
    if any((text, named, key in metadata)):
        require(value.dtype.kind == "U", f"invalid provenance {key}")
        return
    _validate_number(key, value)


def _validate_number(key, value):
    if key.endswith(".includes_exterior"):
        require(value.dtype.kind == "b", f"invalid provenance {key}")
        return
    _numeric(key, value)


def _validate(data):
    graph = _scalar(data.copy(), "declaration") == "graph"
    for key, value in data.items():
        _validate_field(key, value, graph)


def _coverage(count, expected):
    require(type(expected) is int and expected > 0, "invalid episode size")
    require(count == expected, "incomplete string episode")


def _travel(strings, pick, gain, angles, stride):
    wire = strings[pick.string]
    params = (stride, len(strings), pick.string, angles[0], wire.length_m,
              wire.axial_rigidity_n, gain)
    rows = np.zeros((len(angles), 4))
    rows[:, 3] = angles
    width = len(strings) + 3
    size = (len(angles) - 1) * stride * width
    return numeric(400, params, rows, size).reshape(-1, width)[:, 3:]


def shaft_rate(strings, pick, gain):
    return _travel(strings, pick, gain, [0., 1.], 1)[0]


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
        self._check_angles(len(nuts))
        expected = _travel(strings, pick, gain, self.angles_rad, self.stride)
        require(np.array_equal(expected, nuts), "shaft drive mismatch")

    def _check_angles(self, count):
        angles = self.angles_rad
        require(angles.ndim == 1 and angles.dtype == float,
                "invalid shaft readings")
        require(type(self.stride) is int and self.stride > 0,
                "invalid shaft cadence")
        _coverage((angles.size - 1) * self.stride, count)


def _shaft(data, calibration):
    if "shaft.reference" not in data:
        require(calibration is None, "missing shaft calibration")
        return None
    drive = _record(data, "shaft.", Shaft)
    if calibration is not None:
        require(calibration == (drive.reference, drive.tension_n_rad),
                "shaft calibration mismatch")
    return drive


def _binding(data):
    digest = sha256()
    for key in sorted(data):
        value = np.asarray(data[key])
        digest.update(repr((key, value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


class StringRecorder:
    """Retain detached inputs only after each block succeeds."""

    def __init__(self, body, strings, pick, tip_m, *, exterior, sources,
                 outward_trace, distances_m, cavities=(), graph=None,
                 policy="B"):
        strings = tuple(strings)
        loads = tuple(cavities)
        unique = {id(load.state) for load in loads}
        require(len(unique) == len(loads), "duplicate acoustic state")
        self._initial = _snapshot(
            body, strings, pick, tip_m, exterior, tuple(sources),
            outward_trace, distances_m, loads, graph,
        )
        self._initial["first_contact"] = np.array(policy)
        _validate(self._initial)
        live, wires, contact, policy = _session(self._initial.copy())
        self._live = live.enable_response(policy)
        if graph is not None:
            require(body is graph.body, "graph body mismatch")
            require(all(a is b for a, b in zip(loads, graph.loads,
                                               strict=True)),
                    "graph load mismatch")
            check_wires(strings, pick, wires, contact)
        self._wires = wires, contact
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
        data.update(sample=np.arange(self.position),
                    takeup_m=np.vstack(nuts), tips_m=np.vstack(tips))
        if shaft is not None:
            shaft.check(*self._wires, data["takeup_m"])
            _put(data, "shaft.", shaft)
        np.savez(stream, **data, binding=_binding(data))
        payload = stream.getvalue()
        return payload, sha256(payload).hexdigest()


def _read(payload):
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        names = archive.files
        require(len(names) == len(set(names)), "duplicate evidence")
        data = dict(archive)
    require(_integer(data.copy(), "version") == 4,
            "unsupported string evidence")
    binding = _scalar(data, "binding")
    _validate(data)
    return data, binding


def _restore(data, expected, calibration):
    clock = data.pop("sample")
    _coverage(clock.size, expected)
    require(clock.dtype.kind in "iu", "invalid clock type")
    require(np.array_equal(clock, np.arange(expected)), "unordered samples")
    tips = data.pop("tips_m")
    nuts = data.pop("takeup_m")
    require(tips.dtype == nuts.dtype == float, "invalid trajectory precision")
    shaft = _shaft(data, calibration)
    session, strings, pick, policy = _session(data)
    nuts = array(nuts, (expected, len(strings)))
    if shaft is not None:
        shaft.check(strings, pick, nuts)
    return session, nuts, array(tips, (expected, 3)), policy


def restore(payload, sha256_hex, expected_samples, *, calibration=None):
    """Return a fresh session, take-up and pick endpoints in sample order."""
    require(sha256(payload).hexdigest() == sha256_hex, "checksum mismatch")
    try:
        data, binding = _read(payload)
        session, nuts, tips, policy = _restore(
            data.copy(), expected_samples, calibration,
        )
        require(binding == _binding(data), "drive binding mismatch")
        return session.enable_response(policy), nuts, tips
    except (BadZipFile, KeyError, TypeError, IndexError, EOFError,
            AttributeError, OverflowError) as exc:
        raise ValueError("invalid string evidence") from exc
