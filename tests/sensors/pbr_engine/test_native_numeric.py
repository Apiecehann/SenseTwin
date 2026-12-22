"""Verify numeric marshaling, size rejection and diagnostic forwarding."""

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render import native_batch as abi


class Batch:
    def run(self, jobs):
        job, = jobs
        assert job.kind == abi.PbrJobKind.NUMERIC
        d = job.data.numeric
        assert d.operation == 123
        assert (d.n_params, d.n_input, d.n_output) == (1, 2, 1)
        d.output[0] = d.params[0] + d.input[1]


def test_non_contiguous_input():
    data = np.arange(4)[::2]
    result = abi.numeric(123, [0.5], data, 1, batch=Batch())
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [2.5])


@pytest.mark.parametrize("size", [-1, 0, 2**31])
def test_invalid_size(size):
    with pytest.raises(ValueError):
        abi.numeric(123, [], [], size, batch=Batch())


def test_error_index():
    class Failure:
        def run(self, jobs):
            jobs[0].data.numeric.error_index[0] = 4
            raise RuntimeError("operation failed")

    with pytest.raises(RuntimeError, match="123 at index 4"):
        abi.numeric(123, [], range(5), 1, batch=Failure())
