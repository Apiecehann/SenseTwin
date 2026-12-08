"""USD token, number and attribute parsing."""
from __future__ import annotations

import numpy as np

from .usda_regex import (
    _BAD_NUM_SEQ,
    _NON_NL,
    _NUMBER_RE,
    _NUM_TRANS,
    _USDA_LIT_OR_COMMENT,
)


def _mask_usda(text: str) -> str:
    """Replace USDA string literals (single/double/triple-quoted), @asset@ paths, and # comments
    with spaces while preserving exact character offsets and newlines."""
    if not any(ch in text for ch in ('"', "'", '@', '#')):
        return text
    return _USDA_LIT_OR_COMMENT.sub(lambda m: _NON_NL.sub(' ', m.group(0)), text)

def numbers(value):
    if not value or not value.strip():
        return np.empty(0, dtype=np.float64)
    if len(value) > 4096:
        cleaned = value.translate(_NUM_TRANS)
        if not cleaned.strip():
            return np.empty(0, dtype=np.float64)
        if not _BAD_NUM_SEQ.search(cleaned):
            tok_count = len(cleaned.split())
            arr = np.fromstring(cleaned, sep=' ', dtype=np.float64)
            if arr.size == tok_count:
                return arr
    return np.array([float(x) for x in _NUMBER_RE.findall(value)], dtype=np.float64)

def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == '_'

def attr(text, name, default=None, _masked=None):
    masked = _masked if _masked is not None else _mask_usda(text)
    if name not in masked:
        return default
    n = len(masked)
    klen = len(name)
    pos = 0
    while True:
        idx = masked.find(name, pos)
        if idx == -1:
            return default
        pos = idx + klen
        if idx > 0 and (_is_ident_char(masked[idx - 1]) or masked[idx - 1] == ':'):
            continue
        if pos < n and (_is_ident_char(masked[pos]) or masked[pos] == ':'):
            continue
        j = pos
        while j < n and masked[j].isspace():
            j += 1
        if j >= n or masked[j] != '=':
            continue
        j += 1
        while j < n and masked[j].isspace():
            j += 1
        m = _NUMBER_RE.match(masked, j)
        if m:
            return float(m.group(0))
