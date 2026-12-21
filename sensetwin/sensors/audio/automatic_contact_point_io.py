"""Ordered numeric increments embedded in an automatic-contact archive."""
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from .automatic_contact_points import POINT_IDS, validate_increment
from .automatic_contact_interval_schema import LEGACY, VERSION, version

_MEMBER = "contact_points.bin"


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
        if data is None:
            raise ValueError("missing contact_points or duration_s, recapture")
        validate_increment(batch, sample_index=index, start_s=start,
                           substeps=expected_steps(batch, self.previous))
        _check_counts(data, batch.substep_forces)
        self.previous = batch
        return batch


def expected_steps(batch, previous):
    counts = {row.substep_count for row in batch.pair_summaries}
    if len(counts) > 1:
        raise ValueError("inconsistent pair substep counts")
    if counts:
        return counts.pop()
    return _quiet_steps(batch, previous)


def _quiet_steps(batch, previous):
    if "captured_counts" in batch.contact_points:
        return np.size(batch.contact_points["captured_counts"])
    return batch.capture_sequence - (
        previous.capture_sequence if previous else 0)


def _check_counts(data, pairs):
    counts = data.get("captured_counts", data["point_count"])
    if not np.array_equal(counts, data["point_count"]):
        raise ValueError("point counts disagree with capture")
    if pairs is not None:
        check_pairs(data, pairs)


def _keys(rows, steps):
    columns = (rows[name].ravel() for name in POINT_IDS)
    return list(zip(steps, *columns, strict=True))


def check_pairs(points, pairs):
    """Join canonical identities while allowing several points per pair."""
    counts = points["point_count"]
    steps = np.repeat(np.arange(len(counts)), counts)
    keys = _keys(points, steps)
    indices = pairs["substep_index"].ravel()
    measured = set(_keys(pairs, indices))
    if not measured.issubset(keys):
        raise ValueError("missing point for measured pair")
    loaded = np.any(points["force_on_body0_world_n"] != 0, axis=1)
    loaded |= np.any(points["torque_on_body0_contact_nm"] != 0, axis=1)
    if any(keys[i] not in measured for i in np.flatnonzero(loaded)):
        raise ValueError("loaded point without measured pair")
    _pair_clock(points, pairs, indices)


def _pair_clock(points, pairs, indices):
    times = points["substep_time_s"][indices]
    if not np.allclose(times, pairs["substep_time_s"].ravel(),
                       atol=1e-9, rtol=0):
        raise ValueError("point clock disagrees with measured pair")


def write_points(path, factory, header, writer, present):
    if writer is None and not present:
        return
    batches = factory()
    if writer is not None:
        batches = _attach_chunks(batches, writer.point_chunks())
    _write_stream(path, batches, header)
    header["point_counts"] = True


def _write_stream(path, batches, header):
    cursor = PointCursor()
    modes = set()
    tracks = set()
    versions = set()
    with ZipFile(path, "a") as archive:
        with archive.open(_MEMBER, "w", force_zip64=True) as stream:
            for batch in batches:
                _write(stream, cursor.accept(batch).contact_points)
                versions.add(version(batch.contact_points))
                modes.add("solve_checksum" in batch.contact_points)
                tracks.add("body_pose_pre" in batch.contact_points)
    _declare_solves(modes, header)
    _declare_tracks(tracks, header)
    if len(versions) != 1:
        raise ValueError("expected one point stream version")
    header["point_stream"] = versions.pop()


def _declare_tracks(tracks, header):
    if len(tracks) > 1:
        raise ValueError("mixed pose evidence in archive")
    if True in tracks:
        header["step_poses"] = 1


def _declare_solves(modes, header):
    if len(modes) > 1:
        raise ValueError("mixed solve evidence in archive")
    if True in modes:
        header["mjwarp_solves"] = 1


def _attach_chunks(batches, chunks):
    for batch, data in zip(batches, chunks, strict=True):
        yield replace(batch, contact_points=data)


def _write(stream, data):
    payload = BytesIO()
    fields = dict(data)
    if "captured_counts" not in fields:
        fields["_archive_counts"] = data["point_count"]
    np.savez(payload, **fields)
    stream.write(payload.tell().to_bytes(8, "little"))
    stream.write(payload.getbuffer())


def _declared(manifest):
    return not {"point_stream", "mjwarp_solves", "step_poses"}.isdisjoint(
        manifest)


def _solve_version(manifest):
    version = manifest.get("mjwarp_solves")
    if version not in (None, 1):
        raise ValueError("unsupported solve provenance")
    return version


class PointReader(PointCursor):
    def __init__(self, archive, manifest):
        super().__init__()
        self.stream = None
        self.version = manifest.get("point_stream")
        self.solves = _solve_version(manifest)
        self.tracks = manifest.get("step_poses")
        if self.tracks not in (None, 1):
            raise ValueError("unsupported step pose evidence")
        self.counts = manifest.get("point_counts", False)
        count = archive.namelist().count(_MEMBER)
        if not count and not _declared(manifest):
            return
        self.stream = self._open(archive, manifest, count)

    @staticmethod
    def _open(archive, manifest, count):
        if manifest.get("point_stream") not in (LEGACY, VERSION):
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
            data = dict(z)
        return self._validated(batch, data)

    def _validated(self, batch, data):
        # Preserve the original field set for direct (unspooled) saves.
        if "_archive_counts" not in data:
            return self._checked(batch, data)
        counts = data.pop("_archive_counts")
        self._checked(batch, dict(data, captured_counts=counts))
        return replace(batch, contact_points=data)

    def _checked(self, batch, data):
        self._track(data)
        if bool(self.solves) != ("solve_checksum" in data):
            raise ValueError("missing or undeclared solve provenance")
        if self.counts and "captured_counts" not in data:
            raise ValueError("missing captured point counts")
        return self.accept(replace(batch, contact_points=data))

    def _track(self, data):
        if version(data) != self.version:
            raise ValueError("missing or undeclared interval evidence")
        if bool(self.tracks) != ("body_pose_pre" in data):
            raise ValueError("missing or undeclared step poses")

    def finish(self):
        if self.stream is not None and self.stream.read(1):
            raise ValueError("unclaimed contact point increments")
