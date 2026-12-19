"""Ordered numeric increments embedded in an automatic-contact archive."""
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from .automatic_contact_points import validate_increment

_MEMBER = "contact_points.bin"
_VERSION = 2


class PointCursor:
    """Require contiguous sample and time coverage across batches."""

    def __init__(self):
        self.previous = None

    def accept(self, batch):
        index = batch.sample_index
        start = batch.time_s - batch.duration_s
        if self.previous is not None:
            index = self.previous.sample_index + 1
            start = self.previous.time_s
        data = batch.contact_points
        if data is None or "duration_s" not in data:
            raise ValueError("missing contact_points or duration_s, recapture")
        validate_increment(batch, sample_index=index, start_s=start,
                           substeps=np.size(data["duration_s"]))
        self.previous = batch
        return batch


def write_points(path, factory, header, writer, present):
    if writer is None and not present:
        return
    batches = factory()
    if writer is not None:
        batches = _attach_chunks(batches, writer.point_chunks())
    _write_stream(path, batches)
    header["point_stream"] = _VERSION


def _write_stream(path, batches):
    cursor = PointCursor()
    with ZipFile(path, "a") as archive:
        with archive.open(_MEMBER, "w", force_zip64=True) as stream:
            for batch in batches:
                _write(stream, cursor.accept(batch).contact_points)


def _attach_chunks(batches, chunks):
    for batch, data in zip(batches, chunks, strict=True):
        yield replace(batch, contact_points=data)


def _write(stream, data):
    payload = BytesIO()
    np.savez(payload, **data)
    stream.write(payload.tell().to_bytes(8, "little"))
    stream.write(payload.getbuffer())


class PointReader(PointCursor):
    def __init__(self, archive, manifest):
        super().__init__()
        self.stream = None
        count = archive.namelist().count(_MEMBER)
        if not count and "point_stream" not in manifest:
            return
        self.stream = self._open(archive, manifest, count)

    @staticmethod
    def _open(archive, manifest, count):
        if manifest.get("point_stream") != _VERSION:
            raise ValueError("unsupported contact point stream, recapture")
        if count != 1:
            raise ValueError("missing or duplicate contact point stream")
        return archive.open(_MEMBER)

    def attach(self, batch):
        if self.stream is None:
            return batch
        size = int.from_bytes(self.stream.read(8), "little")
        if not size:
            raise ValueError("missing contact point increment")
        with np.load(BytesIO(self.stream.read(size)), allow_pickle=False) as z:
            return self.accept(replace(batch, contact_points=dict(z)))

    def finish(self):
        if self.stream is not None and self.stream.read(1):
            raise ValueError("unclaimed contact point increments")
