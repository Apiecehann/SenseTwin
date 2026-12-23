"""Lossless drive baseline with one independently compressed control frame."""

from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from . import aud05_capture
from .audio_publication import (
    checked, checksum, require, stage, verify_fields,
)
from .physical_frame import pack, unpack
from .physical_scene import TUNING, opening, validate


def _write(stream, name, data):
    with BytesIO() as buffer:
        np.savez(buffer, **data)
        blob = buffer.getvalue()
    stream.writestr(name, blob)
    return sha256(blob).hexdigest()


def _read(stream, name, digest):
    blob = stream.read(name)
    with np.load(BytesIO(blob), allow_pickle=False) as archive:
        require(len(set(archive.files)) == len(archive.files),
                f"duplicate evidence in {name}")
        data = dict(archive)
    require(sha256(blob).hexdigest() == digest, f"changed {name}")
    return data


class Writer:
    def __init__(self, stream, env, ctx):
        self.stream = stream
        self.env = env
        self.ctx = ctx
        self.frames = []
        self.track = None
        scene = opening(env, ctx)
        self.scene = _write(stream, "scene", scene)
        if scene["task"] == TUNING:
            self.track = aud05_capture.Capture(ctx, None, None)

    def append(self):
        data = pack(self.env, self.ctx)
        name = str(len(self.frames))
        self.frames.append(_write(self.stream, name, data))

    def finish(self, outcome):
        require(len(self.frames), "empty drive")
        track = ""
        if self.track is not None:
            data = self.track.finish(len(self.frames)).data
            track = _write(self.stream, "track", data)
        contents = dict(
            version=1, scene=self.scene, track=track, frames=self.frames,
            outcome=json.dumps(outcome, allow_nan=False),
        )
        contents["archive_digest"] = checksum(contents)
        _write(self.stream, "manifest", contents)


@contextmanager
def record(path, env, ctx):
    require(env.num_envs == 1, "drive requires a single world")
    require(ctx.time_s == 0, "expected settled opening")
    with stage(path) as stream:
        with ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=2) as archive:
            writer = Writer(archive, env, ctx)
            yield writer
            require("manifest" in archive.namelist(), "unfinished drive")


def _track(stream, digest, scene, count):
    if scene["task"] != TUNING:
        require(not digest, "unexpected tuning drive")
        return None
    data = _read(stream, "track", digest)
    aud05_capture._check(data)
    require(data["episode_seed"] == scene["seed"], "wrong tuning episode")
    require(len(data["rows"]) == count * 8 + 1, "short tuning drive")
    scene["tuning"] = np.r_[data["scene"], data["rows"][0, 7]]
    scene["tuning"].setflags(write=False)
    return aud05_capture.Archive(data, checksum(data))


class Drive:
    @checked
    def __init__(self, stream):
        self._stream = stream
        names = stream.namelist()
        require(len(names) == len(set(names)), "duplicate drive member")
        with np.load(BytesIO(stream.read("manifest"))) as file:
            manifest = verify_fields(file)
        require(manifest["version"] == 1, "unsupported drive revision")
        self.digest = checksum(manifest)
        self.outcome = json.loads(manifest["outcome"].item())
        self._frames = manifest["frames"]
        self.count = len(self._frames)
        require(self.count > 0, "empty drive")
        missing = set(map(str, range(self.count))).difference(names)
        require(not missing, f"missing frames {sorted(missing)}")
        self.scene = _read(stream, "scene", manifest["scene"].item())
        validate(self.scene)
        self.track = _track(
            stream, manifest["track"].item(), self.scene, self.count,
        )

    @checked
    def _frame(self, i, digest):
        data = _read(self._stream, str(i), digest)
        return unpack(self.scene, data, i)

    def __iter__(self):
        for i, digest in enumerate(self._frames):
            try:
                yield self._frame(i, digest)
            except ValueError as exc:
                raise ValueError(f"frame {i}: {exc}") from exc


@contextmanager
def replay(path):
    """Verify static evidence at open and each frame before delivery."""
    with ZipFile(path) as stream:
        yield Drive(stream)
