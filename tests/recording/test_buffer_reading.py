"""Image and depth payloads preserve their exact bytes (docs/11-recording §6)."""

import numpy as np
import pyarrow as pa
import pytest
from recording.reader_sdk import _buffer_bytes, _bytes_of


@pytest.mark.parametrize("kind", ("flat", "nested", "large", "binary", "empty"))
def test_arrow_payload_bytes_match_the_stored_buffer_even_after_slicing(kind):
    payloads = [bytes(range(256)) * 31, b"\x00\xff\x7f", b""]
    if kind == "binary":
        array = pa.array(payloads, type=pa.binary())
    elif kind == "large":
        array = pa.array(
            [[list(p)] for p in payloads], type=pa.large_list(pa.large_list(pa.uint8()))
        )
    elif kind == "nested":
        array = pa.array(
            [[list(p)] for p in payloads], type=pa.list_(pa.list_(pa.uint8()))
        )
    else:
        array = pa.array([list(p) for p in payloads], type=pa.list_(pa.uint8()))
    for value, expected in zip(array.slice(1), payloads[1:]):
        assert _buffer_bytes(value) == expected
        assert _buffer_bytes(value) == _bytes_of(value.as_py())
