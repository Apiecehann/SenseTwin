"""C layout of one packed coupled string trajectory."""

import ctypes as C

from .native_descriptors import DoublePtr


class PbrStringJob(C.Structure):
    _fields_ = [
        ("input", DoublePtr), ("result", DoublePtr),
        ("inputs", C.c_int32), ("outputs", C.c_int32),
        ("modes", C.c_int32), ("spans", C.c_int32),
        ("air", C.c_int32), ("poles", C.c_int32),
        ("node", C.c_int32), ("samples", C.c_int32)]


class PbrStringsJob(C.Structure):
    _fields_ = PbrStringJob._fields_ + [("strings", C.c_int32)]
