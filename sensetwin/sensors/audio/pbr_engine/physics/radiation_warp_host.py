"""Host packing and publication for Warp radiation contractions."""
import numpy as np

from ..core.constants import C_AIR


def complex_array(real, imag):
    result = np.empty(real.shape, dtype=np.complex128)
    result.real, result.imag = real, imag
    return result


def _numpy_accumulate(distance, frequency, weight, modes, out,
                      frequency_modes):
    from ..core.numeric import numeric

    if not out.size or not weight.size:
        return
    params = [len(weight), len(distance), len(frequency), len(modes),
              int(frequency_modes), C_AIR]
    data = np.concatenate((distance.ravel(), frequency, weight,
                           _complex_data(modes), _complex_data(out)))
    values = numeric(707, params, data, 2 * out.size)
    out[...] = values.view(np.complex128).reshape(out.shape)


def _complex_data(values):
    return np.asarray(values, dtype=np.complex128).ravel().view(np.float64)


def _add_result(out, real, imag):
    from ..core.numeric import numeric

    data = np.concatenate((_complex_data(out), real.ravel(), imag.ravel()))
    values = numeric(708, [], data, 2 * out.size)
    out[...] = values.view(np.complex128).reshape(out.shape)
