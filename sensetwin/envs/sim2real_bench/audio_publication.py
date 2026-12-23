"""Stage complete Bench recordings and check their replay evidence."""

import ast
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


@contextmanager
def stage(path, ready=lambda: True):
    path = Path(path)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    draft = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        if ready():
            os.link(draft, path)
    finally:
        draft.unlink(missing_ok=True)


def checked(reader):
    @wraps(reader)
    def read(*args, **kwargs):
        try:
            return reader(*args, **kwargs)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError,
                BadZipFile, EOFError, OverflowError) as exc:
            reason = f"missing {exc}" if isinstance(exc, KeyError) else exc
            raise ValueError(f"{reason}, recapture required") from exc

    return read


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(fields):
    digest = sha256()
    for key in sorted(fields):
        a = np.asarray(fields[key])
        require(not a.dtype.hasobject, f"invalid {key}")
        digest.update(repr((key, a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def verify_fields(data):
    require(len(set(data.files)) == len(data.files), "duplicate evidence")
    fields = dict(data)
    expected = fields.pop("archive_digest").item()
    require(checksum(fields) == expected, "archive checksum mismatch")
    return fields


def declarations(*patterns):
    """Bind executable declarations independently of comments and layout."""
    root = Path(__file__).parent
    files = sorted({p for pattern in patterns for p in root.glob(pattern)})
    return checksum({p.name: _tree(p) for p in files})


def _tree(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    return ast.dump(tree)


def exact(name, value, reference, frame):
    a, b = np.asarray(value), np.asarray(reference)
    label = f"{name} replay mismatch at frame {frame}"
    require((a.shape, a.dtype) == (b.shape, b.dtype), label + " layout")
    require(np.isfinite(a).all(), label + " nonfinite")
    if a.tobytes() != b.tobytes():
        mask = a.ravel().view(np.uint8) != b.ravel().view(np.uint8)
        i = int(mask.argmax()) // a.itemsize
        pos = tuple(map(int, np.unravel_index(i, a.shape)))
        raise ValueError(f"{label}, index {pos}")


def canonical(data):
    return json.dumps(data, default=sorted, allow_nan=False,
                      sort_keys=True, separators=(",", ":"))


def manifest_digest(data):
    return sha256(canonical(data).encode()).hexdigest()
