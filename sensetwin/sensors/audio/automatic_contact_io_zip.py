"""Sequential nested-NPY member reads without whole-archive decompression."""
from __future__ import annotations

import struct
import zlib
from zipfile import ZIP_STORED, ZipFile

import numpy as np

_LOCAL = struct.Struct("<4s5H3I2H")
_CENTRAL = struct.Struct("<4s6H3I5H2I")


class NestedNpyReader:
    """Seek and stream one NPY member inside a ZIP-backed NPZ member."""

    def __init__(self, archive, member="arrays.npz"):
        self.archive = archive
        self.info = archive.getinfo(member)
        self.nested = ZipFile(archive.open(self.info))

    def rows(self, name, *, width):
        """Yield one row at a time using bounded buffers and seeks."""
        stream = _open_member(self.nested, name)
        try:
            shape, dtype = _npy_header(stream)
            if shape[1:] != (width,):
                raise ValueError(f"invalid artifact array width for {name}")
            for _ in range(shape[0]):
                yield _npy_row(stream, dtype, width)
        finally:
            stream.close()


def _npy_header(stream):
    version = np.lib.format.read_magic(stream)
    shape, dtype = _versioned_header(stream, version)
    if dtype.hasobject:
        raise ValueError("object arrays are not portable")
    return shape, dtype


def _open_member(nested, name):
    try:
        return nested.open(name + ".npy")
    except KeyError as error:
        raise ValueError("artifact numeric array is missing") from error


def _versioned_header(stream, version):
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream)[:3:2]
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(stream)[:3:2]
    raise ValueError("unsupported nested NPY version")


def _npy_row(stream, dtype, width):
    size = dtype.itemsize * width
    payload = stream.read(size)
    if len(payload) != size:
        raise ValueError("truncated nested NPY row")
    return np.frombuffer(payload, dtype=dtype).astype(float)


class NestedZipWriter:
    """Write stored nested members sequentially with a real ZIP directory."""

    def __init__(self, stream):
        self.stream = stream
        self.rows = []
        self.offset = 0

    def append(self, name, write):
        offset = self.offset
        encoded = name.encode("utf-8")
        digest = zlib.crc32(b"")
        size = 0
        self.stream.write(_LOCAL.pack(
            b"PK\x03\x04", 20, 8, ZIP_STORED, 0, 0, 0, 0, 0,
            len(encoded), 0))
        self.stream.write(encoded)
        self.offset += _LOCAL.size + len(encoded)
        writer = self

        class Sink:
            def write(_, payload):
                nonlocal digest, size
                digest = zlib.crc32(payload, digest)
                size += len(payload)
                writer.offset += len(payload)
                writer.stream.write(payload)
                return len(payload)

            def flush(_):
                return None

        write(Sink())
        self.stream.write(struct.pack("<4s3I", b"PK\x07\x08", digest,
                                      size, size))
        self.offset += 16
        self.rows.append((encoded, digest, size, offset))

    def close(self):
        start = self.offset
        for encoded, digest, size, offset in self.rows:
            self.stream.write(_CENTRAL.pack(
                b"PK\x01\x02", 20, 20, 8, ZIP_STORED, 0, 0,
                digest, size, size, len(encoded), 0, 0, 0, 0, 0, offset))
            self.stream.write(encoded)
            self.offset += 46 + len(encoded)
        size = self.offset - start
        self.stream.write(struct.pack(
            "<4s4H2IH", b"PK\x05\x06", 0, 0, len(self.rows),
            len(self.rows), size, start, 0))
