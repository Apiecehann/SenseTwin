"""Bounded streaming writer and reader for measured substep-force sidecars."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZIP_STORED

import numpy as np

from .automatic_contact_io_zip import NestedZipWriter
from .automatic_contact_substep_schema import (
    DTYPES, FIELD_ORDER, ROW_BYTES, SCHEMA_VERSION, UNITS, WIDTHS,
)


class ContactSubstepWriter:
    """Spool bounded drains without retaining episode history in RAM."""

    def __init__(self, root=None):
        root = Path(root) if root is not None else _default_root()
        root.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(
            prefix="contact-substeps-", dir=root))
        self.counts = {name: 0 for name in FIELD_ORDER}
        self.chunks = []
        self.closed = False

    def append(self, forces) -> None:
        _check_open(self)
        if forces.overflowed:
            raise RuntimeError(
                "substep force capacity exceeded; capture reset")
        arrays = forces.arrays
        count = len(arrays["sequence"])
        self._validate(arrays, count)
        index = len(self.chunks)
        path = self.root / f"chunk-{index:08d}.npz"
        points = forces.contact_points or {}
        np.savez(path, **arrays, **{
            "point." + name: data for name, data in points.items()})
        self.chunks.append(path)
        for name in FIELD_ORDER:
            self.counts[name] += count

    def point_chunks(self):
        for chunk in self.chunks:
            with np.load(chunk, allow_pickle=False) as arrays:
                yield {key[6:]: arrays[key] for key in arrays.files
                       if key.startswith("point.")}

    def _validate(self, arrays, count):
        if set(arrays) != set(FIELD_ORDER):
            raise ValueError("substep force fields do not match schema v2")
        for name in FIELD_ORDER:
            _validate_array(name, arrays[name], count)

    def manifest(self):
        return {
            "schema": "sensetwin.audio.contact_substeps",
            "schema_version": SCHEMA_VERSION,
            "row_count": self.counts["sequence"],
            "row_bytes": ROW_BYTES,
            "fields": {name: {
                "dtype": DTYPES[name], "width": WIDTHS[name],
                "units": UNITS[name], "clock_semantics": (
                    "substep end, float64, physics-step-count anchored")
                if name == "substep_time_s" else None,
            } for name in FIELD_ORDER},
            "force_reconstruction": "impulse / dt; dt is not stored",
            "sequence_semantics": (
                "control batch capture_sequence repeated on every row"),
            "chunk_count": len(self.chunks),
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".partial")
        try:
            self._write(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
            self.close()

    def _write(self, path):
        with ZipFile(path, "w", ZIP_STORED) as archive:
            with archive.open("arrays.npz", "w", force_zip64=True) as nested:
                writer = NestedZipWriter(nested)
                for name in FIELD_ORDER:
                    writer.append(name + ".npy", lambda stream, name=name:
                                  self._write_field(stream, name))
                writer.close()
        with ZipFile(path, "a", ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", json.dumps(
                self.manifest(), sort_keys=True))

    def _write_field(self, stream, name):
        np.lib.format.write_array_header_1_0(stream, {
            "descr": np.lib.format.dtype_to_descr(np.dtype(DTYPES[name])),
            "fortran_order": False,
            "shape": (self.counts[name], WIDTHS[name]),
        })
        for chunk in self.chunks:
            with np.load(chunk, allow_pickle=False) as arrays:
                stream.write(arrays[name].tobytes())

    def close(self):
        if not self.closed:
            shutil.rmtree(self.root)
            self.chunks.clear()
            self.closed = True


class ContactSubstepReader:
    """Lazy bounded batches from the independent sidecar."""

    def __init__(self, path, batch_rows=65536):
        self.archive = ZipFile(path)
        try:
            self._load_manifest(batch_rows)
        except Exception:
            self.archive.close()
            raise

    def _load_manifest(self, batch_rows):
        self.manifest = json.loads(self.archive.read("manifest.json"))
        version = self.manifest.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError("unsupported contact substep schema")
        if batch_rows <= 0:
            raise ValueError("batch_rows must be positive")
        self.fields = FIELD_ORDER
        self.batch_rows = batch_rows
        self.row_count = int(self.manifest["row_count"])
        self._validate_manifest()

    def _validate_manifest(self):
        fields = self.manifest.get("fields", {})
        if set(fields) != set(self.fields):
            raise ValueError("contact substep manifest fields do not match")
        _validate_manifest_dimensions(self)
        for name in self.fields:
            _validate_manifest_field(name, fields[name])

    def iter_batches(self):
        nested = ZipFile(self.archive.open("arrays.npz"))
        try:
            _validate_members(nested, self.fields)
            streams = {name: nested.open(name + ".npy")
                       for name in self.fields}
            headers = {name: _header(streams[name], name)
                       for name in self.fields}
            if any(count != self.row_count for count in headers.values()):
                raise ValueError("substep array row counts disagree")
            rows = 0
            while rows < self.row_count:
                batch = _read_batch(
                    streams, min(self.batch_rows, self.row_count - rows))
                rows += len(batch["sequence"])
                yield batch
        finally:
            nested.close()

    def close(self):
        self.archive.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def open_contact_substeps(path, batch_rows=65536):
    return ContactSubstepReader(path, batch_rows)


def _default_root():
    if os.name == "nt":
        return Path("C:/temp/SenseTwin/automatic-contact-substeps")
    return Path.home() / "temp" / "SenseTwin" / "automatic-contact-substeps"


def _validate_array(name, values, count):
    width = WIDTHS[name]
    shape = (count, width) if width > 1 else (count,)
    if values.shape != shape or values.dtype != np.dtype(DTYPES[name]):
        raise ValueError(f"invalid substep force array {name}")


def _check_open(writer):
    if writer.closed:
        raise RuntimeError("substep writer is closed")


def _validate_manifest_dimensions(reader):
    if reader.row_count < 0 or reader.manifest.get("row_bytes") != ROW_BYTES:
        raise ValueError("invalid contact substep manifest dimensions")


def _validate_manifest_field(name, record):
    if (record.get("dtype") != DTYPES[name]
            or record.get("width") != WIDTHS[name]
            or record.get("units") != UNITS[name]):
        raise ValueError(f"invalid contact substep field {name}")


def _validate_members(nested, fields):
    names = sorted(name + ".npy" for name in fields)
    if sorted(nested.namelist()) != names:
        raise ValueError("contact substep arrays disagree with manifest")


def _header(stream, name):
    version = np.lib.format.read_magic(stream)
    if version != (1, 0):
        raise ValueError("unsupported contact substep NPY version")
    shape, _order, dtype = np.lib.format.read_array_header_1_0(stream)
    expected = (WIDTHS[name],)
    if (dtype != np.dtype(DTYPES[name]) or dtype.hasobject
            or shape[1:] != expected):
        raise ValueError(f"invalid contact substep array {name}")
    return shape[0]


def _read_batch(streams, batch_rows):
    batch = {}
    for name, stream in streams.items():
        dtype = np.dtype(DTYPES[name])
        size = batch_rows * WIDTHS[name] * dtype.itemsize
        payload = stream.read(size)
        if len(payload) != size:
            raise ValueError("truncated contact substep array")
        batch[name] = np.frombuffer(payload, dtype=dtype).reshape(
            batch_rows, WIDTHS[name]).copy()
    return batch
