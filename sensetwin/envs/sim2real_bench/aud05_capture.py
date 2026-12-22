"""A05 raw physics archive. This module needs no acoustic runtime."""

from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TASK = "aud_05_bimanual_ukulele_tuning"
DEFAULT = __package__ + ".empirical_a05:instrument"
BINDING = "ukulele.joint_pos[0] rad; plectrum.root_link_pose_w m xyzw"
SR = 48000
STRIDE = 200
FRAME = 1600


def require(ok, message):
    if not ok:
        raise ValueError(message)


def configure(task, *, only=False, factory=None):
    require(task.task_id == TASK, "drive recording requires A05")
    result = copy(task)
    result.drive_only = only
    result.record_drive = True
    if only:
        require(factory is None, "drive-only uses the A05 scene snapshot")
        result.strict_outputs = frozenset()
    else:
        require(callable(factory), "record-drive requires strict audio")
    return result


def sample(time_s):
    x = time_s * SR
    require(abs(round(x) - x) < 1e-6, "unaligned A05 sample boundary")
    return round(x)


def row(ctx):
    import torch

    pose = ctx.scene["plectrum"].data.root_link_pose_w.torch
    shaft = ctx.scene["ukulele"].data.joint_pos.torch
    return torch.cat((pose[0, :7].detach(), shaft[0, :1].detach()))


def calibration(model):
    # Hash local declarations only. Never deserialize archive objects.
    from pickle import dumps

    return sha256(dumps(model, protocol=5)).hexdigest()


def identity(factory):
    return factory.__module__ + ":" + factory.__qualname__


def scene_digest():
    # Bind the default factory and scene declaration without importing them.
    source = Path(__file__)
    digest = sha256()
    for name in ("empirical_a05", "aud05_instrument", "aud05_sensing"):
        text = source.with_name(name + ".py").read_text(encoding="utf8")
        digest.update(text.encode())
    return digest.hexdigest()


def checksum(fields):
    digest = sha256()
    for key in sorted(fields):
        a = np.asarray(fields[key])
        digest.update(repr((key, a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def _check_rows(data, count):
    rows = data["rows"]
    require(rows.shape == (count, 8), "invalid A05 bindings")
    require(rows.dtype == np.float64, "invalid A05 endpoints")
    require(np.isfinite(rows).all(), "nonfinite A05 endpoints")
    scene = data["scene"]
    require(scene.dtype == np.float64, "invalid A05 scene type")
    require(scene.shape == (3,), "invalid A05 initial state")
    require(np.isfinite(scene).all(), "nonfinite A05 scene")
    require(scene[0] > 0, "invalid A05 target")


def _check(data):
    require(data["version"].item() == 1, "invalid A05 drive version")
    require(data["binding"].item() == BINDING, "invalid A05 binding")
    require(data["task"].item() == TASK, "invalid A05 scene")
    require(data["sample_rate"].item() == SR, "invalid A05 clock")
    require(data["stride"].item() == STRIDE, "invalid A05 stride")
    ticks = data["ticks"]
    require(ticks.dtype == np.int64, "invalid A05 timestamps")
    require(ticks.size > 1, "empty A05 episode")
    expected = np.arange(ticks.size) * STRIDE
    require(np.array_equal(ticks, expected), "missing A05 physics step")
    _check_rows(data, ticks.size)


@dataclass(frozen=True)
class Archive:
    data: dict
    digest: str

    def opening(self):
        target, cents, zero = self.data["scene"].tolist()
        ns = SimpleNamespace
        shaft = ns(torch=self.data["rows"][:1, 7:].copy())
        pose = ns(torch=self.data["rows"][:1, :7].copy())
        return ns(
            target_hz=target, initial_cents=cents, shaft_zero=zero,
            time_s=0., scene={
                "ukulele": ns(data=ns(joint_pos=shaft)),
                "plectrum": ns(data=ns(root_link_pose_w=pose)),
            },
        )

    def bind(self, factory, replace):
        require(checksum(self.data) == self.digest, "changed drive")
        if not replace:
            require(self.data["scene_digest"].item() == scene_digest(),
                    "A05 scene or calibration declaration changed")
            require(identity(factory) == self.data["factory"].item(),
                    "A05 calibration factory mismatch")
        model = factory(self.opening())
        expected = self.data["calibration"].item()
        if expected and not replace:
            require(calibration(model) == expected, "changed calibration")
        return model

    def save(self, path):
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, **self.data, digest=self.digest)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    digest = data.pop("digest").item()
    require(checksum(data) == digest, "A05 drive checksum mismatch")
    _check(data)
    return Archive(data, digest)


class Capture:
    """Observe settled pose and every post-brake endpoint."""

    def __init__(self, ctx, factory, model):
        require(ctx.time_s == 0, "bind A05 before stepping")
        require(not hasattr(ctx, "raw_drive"), "duplicate A05 drive")
        self.declaration = scene_digest()
        self.factory = identity(factory) if factory else DEFAULT
        self.model = calibration(model) if model is not None else ""
        self.scene = np.array([
            ctx.target_hz, ctx.initial_cents, getattr(ctx, "shaft_zero", 0.),
        ], dtype=float)
        self.rows = [row(ctx)]
        self.brake = ctx.on_contact_substep
        require(callable(self.brake), "set up A05 before binding")
        ctx.raw_drive = self
        ctx.on_contact_substep = self.capture

    def capture(self, ctx, end_s):
        tick = sample(end_s)
        require(tick == len(self.rows) * STRIDE, "missing A05 physics step")
        self.brake(ctx, end_s)
        self.rows.append(row(ctx))

    def finish(self, frames):
        import torch

        count = len(self.rows)
        require((count - 1) * STRIDE == frames * FRAME, "short A05 drive")
        data = dict(
            version=1, task=TASK, binding=BINDING,
            sample_rate=SR, stride=STRIDE, scene=self.scene,
            ticks=np.arange(count, dtype=np.int64) * STRIDE,
            rows=torch.stack(self.rows).cpu().numpy().astype(float),
            factory=self.factory, calibration=self.model,
            scene_digest=self.declaration,
        )
        data = {key: np.asarray(value) for key, value in data.items()}
        _check(data)
        return Archive(data, checksum(data))


def finish(ctx, frames, recording):
    capture = getattr(ctx, "raw_drive", None)
    if capture is None:
        return recording
    archive = capture.finish(frames)
    if recording is None:
        return SimpleNamespace(frames=frames, patches=None, raw=archive)
    return _attach(recording, archive)


def _attach(recording, archive):
    from dataclasses import replace

    if isinstance(recording, SimpleNamespace):
        recording.raw = archive
        return recording
    return replace(recording, raw=archive)


def save(recording, path):
    raw = getattr(recording, "raw", None)
    if raw is not None:
        raw.save(path.with_name(path.stem + "_drive.npz"))
