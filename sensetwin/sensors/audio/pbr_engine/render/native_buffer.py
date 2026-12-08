"""The buffer address a native export reads.

Every native export takes float64 arrays through ``ctypes``. A Python array
carries no such address, so one is taken from its contiguous buffer.
"""
from __future__ import annotations

import ctypes as C

import numpy as np


def float64_buffer_address(array: np.ndarray):
    """Address of a contiguous float64 buffer for the native ABI."""
    return array.ctypes.data_as(C.POINTER(C.c_double))
