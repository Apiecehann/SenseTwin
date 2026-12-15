"""Incremental top-level manifest parsing with bounded batch metadata."""
from __future__ import annotations

import json
import codecs


def read_manifest(archive):
    """Return metadata and seek cookies for a later bounded batch scan."""
    stream = archive.open("manifest.json")
    parser = _JsonStream(stream)
    metadata, batches = _object(parser)
    return metadata, batches


def read_batches(archive, location):
    """Reopen at the batch array and yield one decoded object at a time."""
    start, _ = location
    stream = archive.open("manifest.json")
    stream.seek(start)
    yield from _batches(_JsonStream(stream))


def _object(parser):
    parser.expect("{")
    metadata = {}
    location = None
    parser.skip_space()
    if parser.peek() == "}":
        parser.read(1)
        return metadata, location
    for found in _members(parser, metadata):
        location = _remember(location, found)
    return metadata, location


def _members(parser, metadata):
    while True:
        found = _member(parser, metadata)
        yield found
        parser.skip_space()
        if parser.peek() == "}":
            parser.read(1)
            return
        parser.expect(",")


def _member(parser, metadata):
    key = parser.value()
    parser.expect(":")
    if key != "batches":
        metadata[key] = parser.value()
        return None
    return _batch_location(parser)


def _remember(location, found):
    return location if found is None else found


def _batch_location(parser):
    parser.expect("[")
    start = parser.consumed
    for _ in _batches(parser):
        pass
    return start, parser.consumed


def _batches(parser):
    while parser.peek() != "]":
        yield parser.value()
        parser.skip_space()
        if parser.peek() == ",":
            parser.read(1)
    parser.read(1)


class _JsonStream:
    def __init__(self, stream):
        self.stream = stream
        self.buffer = ""
        self.position = 0
        self.eof = False
        self.decoder = json.JSONDecoder()
        self.utf8 = codecs.getincrementaldecoder("utf-8")()
        self.loaded = 0

    @property
    def consumed(self):
        return self.loaded - len(self.buffer) + self.position

    def _fill(self):
        self.buffer = self.buffer[self.position:]
        self.position = 0
        raw = self.stream.read(65536)
        self.loaded += len(raw)
        chunk = self.utf8.decode(raw)
        self.eof = not chunk
        self.buffer += chunk

    def skip_space(self):
        while self._available() and self._skip_one():
            pass

    def _skip_one(self):
        if not self.buffer[self.position].isspace():
            return False
        self.position += 1
        return True

    def _available(self):
        self._compact()
        if self.position < len(self.buffer):
            return True
        if self.eof:
            return False
        self._fill()
        return bool(self.buffer)

    def _compact(self):
        if self.position > 65536:
            self._fill()

    def peek(self):
        self.skip_space()
        if self.position >= len(self.buffer):
            raise ValueError("unexpected end of manifest JSON")
        return self.buffer[self.position]

    def read(self, size):
        value = self.buffer[self.position:self.position + size]
        self.position += len(value)
        return value

    def expect(self, token):
        self.skip_space()
        if self.read(len(token)) != token:
            raise ValueError("invalid automatic-contact manifest JSON")

    def value(self):
        self.skip_space()
        while True:
            value = self._decode()
            if value is not _MISSING:
                return value
            self._fill_or_fail()

    def _fill_or_fail(self):
        if self.eof:
            raise ValueError("incomplete manifest JSON value")
        self._fill()

    def _decode(self):
        try:
            value, end = self.decoder.raw_decode(
                self.buffer, self.position)
        except json.JSONDecodeError:
            return _MISSING
        self.position = end
        return value


_MISSING = object()
